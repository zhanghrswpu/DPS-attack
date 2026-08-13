# the --num option value need to be set less than or equal to your src images numbers.
python eval.py --model IRSE50 --dataset ffhq --t 50 --save res --num 5

python -m pytorch_fid res/img celeba-hq_sample/src

python psnr_ssim.py --dir0 celeba-hq_sample/src --dir1 res/img