# train without pipeline
# python train.py --model-path /dir/of/model/phi3_ft.pt --freeze 20 --lr 1e-06 --pseudo-lr 1e-09 --num-neg-data 6 --neg-data-alpha 1.0 --batch-size 8 --epochs 2 --gradient-accumulation-steps 8 --eval-grad-acc-steps 100 --save-opt-mode SaveWithModel --set-ct-parameter --theta-all --psi-attn --experiment-name train_phi3_theta_all_psi_attn
# generate
# python generate.py --model-path /ckp/save/dir/train_phi3_theta_all_psi_attn_lr_1e-06_plr_1e-09_ndn_6_nda_1.0_gas_8_ckp_xxxxxx.pt --test-dataset humaneval --experiment-name generation_humaneval_theta_all_psi_attn_lr_1e-06_plr_1e-09_ndn_6_nda_1.0_gas_8_ckp_xxxxxx

# train with pipeline
# python train_pipeline.py --model-path /dir/of/model/phi3_ft.pt --lr 1e-06 --pseudo-lr 1e-09 --neg-data-num 14 --save-opt-mode SaveWithModel --set-ct-parameter --theta-mlp --psi-attn --experiment-name train_phi3_pipeline_theta_mlp_psi_attn
# generate
# python generate.py --model-path /ckp/save/dir/train_phi3_pipeline_theta_mlp_psi_attn_lr_1e-06_plr_1e-09_ndn_14_nda_1.0_gas_8_ckp_xxxxxx.pt --test-dataset humaneval --experiment-name generation_humaneval_theta_mlp_psi_attn_lr_1e-06_plr_1e-09_ndn_14_nda_1.0_gas_8_ckp_xxxxxx
