import torch
from torch import nn
from utils import setup_seed, get_fr_model, initialize_model, asr_calculation
import os
from FaceParsing.interface import FaceParsing
from dataset import base_dataset
from torchvision import transforms
import torch.nn.functional as F
from torchvision.utils import save_image
import argparse
from torch.utils.data import Subset

torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

seed = 0
setup_seed(0)

@torch.no_grad()
def main(args):
    h = 512
    w = 512
    txt = ''
    ddim_steps = 45
    scale = 0
    classifier_scale = args.s
    batch_size = 1
    num_workers = 0

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    transform = transforms.Compose([transforms.Resize((512, 512)),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
    if args.dataset == 'celeba':
        dataset = base_dataset(dir='./celeba-hq_sample', transform=transform)
    elif args.dataset == 'ffhq':
        dataset = base_dataset(dir='./ffhq_sample', transform=transform)
    # dataset = base_dataset(dir='./s', transform=transform)
    dataset = Subset(dataset, [x for x in range(min(args.num, len(dataset)))])
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    sampler = initialize_model('configs/stable-diffusion/v2-inpainting-inference.yaml',
                               'pretrained_model/512-inpainting-ema.ckpt')
    model = sampler.model

    attack_model_names = [args.model]
    attack_model_dict = {'IR152': get_fr_model('IR152'), 'IRSE50': get_fr_model('IRSE50'),
                         'FaceNet': get_fr_model('FaceNet'), 'MobileFace': get_fr_model('MobileFace')}
    cos_sim_scores_dict = {args.model: []}

    # ensure save dirs exist and prepare result txt
    os.makedirs(args.save, exist_ok=True)
    os.makedirs(os.path.join(args.save, 'advImg'), exist_ok=True)
    # os.makedirs(os.path.join(args.save, 'msk'), exist_ok=True)
    results_txt_path = os.path.join(args.save, 'results.txt')
    # write header (overwrite previous results.txt)
    with open(results_txt_path, 'w', encoding='utf-8') as rf:
        rf.write("idx,model,cosine_similarity\n")

    for attack_model_name in attack_model_names:
        attack_model = attack_model_dict[attack_model_name].to(device)

        
        ensemble_classifiers = {k: v.to(device) for k, v in attack_model_dict.items() if k != attack_model_name}
        
        resize = nn.AdaptiveAvgPool2d((112, 112)) if attack_model_name != 'FaceNet' else nn.AdaptiveAvgPool2d((160, 160))
        with torch.no_grad():
            for i, (image, tgt_image, img_name) in enumerate(dataloader):
                tgt_image = tgt_image.to(device)
                B = image.shape[0]

                face_parsing = FaceParsing().to(device)
                pred = face_parsing(image.to(device))

                # Build a unified w_struct that covers the entire image.
                # High w_struct means MORE structure preservation.
                w_struct = torch.full_like(pred, 0.05, dtype=torch.float32)  # Non-sensitive areas get low weight

                # Eyes: 0.95 (Highest preservation)
                w_struct[pred == 4] = 0.95
                w_struct[pred == 5] = 0.95
                # Mouth: 0.8
                w_struct[pred == 10] = 0.8
                w_struct[pred == 11] = 0.8
                w_struct[pred == 12] = 0.8
                # Cheeks (skin): 0.7
                w_struct[pred == 1] = 0.7
                # Eyebrows and Nose: 0.55
                w_struct[pred == 2] = 0.55
                w_struct[pred == 6] = 0.55
                w_struct[pred == 7] = 0.55
                # Ears: 0.4
                w_struct[pred == 3] = 0.4
                # Neck: 0.3
                w_struct[pred == 14] = 0.3
                # Hair: 0.1
                w_struct[pred == 13] = 0.1
                # background: 0.05
                w_struct[pred == 17] = 0.05

                # Reshape mask for latent space
                w_struct = w_struct.reshape(B, 1, h, w)

                # Downsample to latent space size and expand channels
                latent_h, latent_w = h // 8, w // 8
                w_struct_latent = F.interpolate(w_struct, size=(latent_h, latent_w), mode='bilinear', align_corners=True)

                w_struct_latent = w_struct_latent.expand(-1, 4, -1, -1).to(device)

                # This defines the "repaint area"
                mask_for_inpainting = (w_struct < 0.1).float().reshape(B, 1, h, w)
                # This defines the "repaint area"，此处改为全图攻击，mask全为1
                # mask_for_inpainting = torch.ones((B, 1, h, w), dtype=torch.float32, device=device)

                # This creates the "conditional image"
                masked_image = image.to(device) * (mask_for_inpainting.to(device) < 0.5)

                batch = {
                    "image": image.to(device),
                    "txt": batch_size * [txt],
                    "mask": mask_for_inpainting.to(device),
                    "masked_image": masked_image.to(device),
                }

                c = model.cond_stage_model.encode(batch["txt"])
                c_cat = list()
                for ck in model.concat_keys:
                    cc = batch[ck].float()
                    if ck != model.masked_image_key:
                        bchw = [batch_size, 4, h // 8, w // 8]
                        cc = torch.nn.functional.interpolate(cc, size=bchw[-2:])
                    else:
                        cc = model.get_first_stage_encoding(model.encode_first_stage(cc))
                    c_cat.append(cc)
                c_cat = torch.cat(c_cat, dim=1)

                # cond
                cond = {"c_concat": [c_cat], "c_crossattn": [c]}

                # uncond cond
                uc_cross = model.get_unconditional_conditioning(batch_size, "")
                uc_full = {"c_concat": [c_cat], "c_crossattn": [uc_cross]}

                shape = [model.channels, h // 8, w // 8]

                # start code
                _t = args.t  # 0-999
                z = model.get_first_stage_encoding(model.encode_first_stage(image.to(device)))
                t = torch.tensor([_t] * batch_size, device=device)
                z_t = model.q_sample(x_start=z, t=t)

                samples_cfg, intermediates = sampler.sample(
                    ddim_steps,
                    batch_size,
                    shape,
                    cond,
                    verbose=False,
                    eta=1.0,
                    unconditional_guidance_scale=scale,
                    unconditional_conditioning=uc_full,
                    x_T=z_t,
                    _t=_t + 1,
                    log_every_t=1,
                    classifier=ensemble_classifiers, 
                    classifier_scale=classifier_scale,
                    classifier_name="Ensemble", 
                    x_target=tgt_image,
                    x_origin=image.to(device),
                    w_struct=w_struct_latent
                )

                x_samples_ddim = model.decode_first_stage(samples_cfg)
                result = torch.clamp(x_samples_ddim, min=-1, max=1)

                print(i, batch_size)
                for x in range(result.shape[0]):
                    base_name, ext = os.path.splitext(img_name[x])
                    adv_name = f'{base_name}_adv.png'
                    msk_name = f'{base_name}_m.png'
                    save_image((result[x] + 1) / 2, os.path.join(args.save, 'advImg', adv_name))
                    # save_image((image[x].cpu() + 1) / 2, os.path.join(args.save, 'msk', msk_name))

                # compute features and cosine similarity
                feature1 = attack_model(resize(result)).reshape(B, -1)
                feature2 = attack_model(resize(tgt_image)).reshape(B, -1)

                score = F.cosine_similarity(feature1, feature2)
                print(score)
                cos_sim_scores_dict[attack_model_name] += score.tolist()

                # append per-image scores to results.txt
                with open(results_txt_path, 'a', encoding='utf-8') as rf:
                    for x_idx in range(score.shape[0]):
                        global_idx = i * batch_size + x_idx
                        rf.write(f"{global_idx},{attack_model_name},{float(score[x_idx]):.6f}\n")

    # compute asr and write summary to results.txt
    summary = asr_calculation(cos_sim_scores_dict)
    with open(results_txt_path, 'a', encoding='utf-8') as rf:
        rf.write("\n=== ASR SUMMARY ===\n")
        rf.write(summary + "\n")

 
 
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='IRSE50')
    parser.add_argument('--dataset', type=str, default='celeba')
    parser.add_argument('--num', type=int, default='1000')
    parser.add_argument('--t', type=int, default=200)
    parser.add_argument('--save', type=str, default='res')
    parser.add_argument('--s', type=int, default=300)
    args = parser.parse_args()
    
    main(args)


