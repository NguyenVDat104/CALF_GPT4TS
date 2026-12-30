import argparse
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

'''
    cd  /p/selfdrivingpj/projects_time/LLaTA/ ; conda activate  llm 
    du -h --max-depth=0
'''
    
if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    
    parser = argparse.ArgumentParser(description='TimesNet')
    
    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')
    
    # model define
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=768, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--task_loss', type=str, default='l1', choices=['l1', 'mse', 'smooth_l1', 'huber', 'smape', 'mape', 'mase'], help='task supervised loss function')
    parser.add_argument('--distill_loss', type=str, default='l1', choices=['l1', 'mse', 'smooth_l1', 'huber', 'cosine', 'contrastive', 'kl_div'], help='intermediate representation distillation loss function (e.g. cosine for DINO-V3)')
    parser.add_argument('--logits_loss', type=str, default='l1', choices=['l1', 'mse', 'smooth_l1', 'huber', 'cosine', 'kl_div'], help='output logits distillation loss function')

    # GPU
    parser.add_argument('--use_gpu', type=lambda v: v.lower() in ('true','1'), default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')
    
    # self
    parser.add_argument('--tmax', type=int, default=20)
    parser.add_argument('--cos', type=int, default=1)

    # lora
    parser.add_argument('--r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.1)

    # align
    parser.add_argument('--word_embedding_path', type=str, default="wte_pca_500.pt")

    # loss weight
    parser.add_argument('--task_w', type=float, default=1.0)
    parser.add_argument('--feature_w', type=float, default=0.01)
    parser.add_argument('--logits_w', type=float, default=1.0)
    
    # gpt
    parser.add_argument('--gpt_layers', type=int, default=32, help='number of hidden layers in gpt')
    
    # few shot percentage
    parser.add_argument('--percent', type=int, default=100, help='few shot percentage')

    # Test training data size  
    parser.add_argument('--train_ratio', type=float, default=1.0)
    
    # Save Result in this file 
    parser.add_argument('--log_fine_name',required=True , type=str, default='')

    # Add nosise to wordEmb or Posi
    parser.add_argument('--noise_scale',required=False , type=float, default=-100)
    
    # dinov3
    parser.add_argument('--backbone', type=str, default='gpt2', choices=['gpt2', 'dinov3'], help='backbone model architecture, options: [gpt2, dinov3]')
    parser.add_argument('--encoder', type=str, default='pca', choices=['pca', 'dinov3', 'adaptive'], help='input encoder architecture, options: [pca, dinov3, adaptive]')
    parser.add_argument('--dinov3_model_name', type=str, default='facebook/dinov3-vitb16-pretrain-lvd1689m', help='HuggingFace checkpoint or local path for DINO-V3')
    parser.add_argument('--dinov3_layers', type=int, default=6, help='number of layers for DINO-V3 backbone')
    parser.add_argument('--dinov3_pretrained', type=int, choices=[0, 1], default=1, help='1: require compatible pretrained weights; 0: train custom architecture from scratch')

    parser.add_argument('--bootstrap_eval', type=int, choices=[0, 1], default=0)
    parser.add_argument('--window_stride', type=int, default=1)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.lora and args.backbone != "gpt2":
        parser.error("--lora requires GPT-2")
    if args.backbone == 'dinov3' and 'randomInit' in args.model_id:
        parser.error("randomInit is a GPT-2 ablation")
    if args.n_heads <= 0 or args.d_model <= 0 or args.d_model % args.n_heads:
        parser.error("d_model must be positive and divisible by n_heads")
    if args.d_model != 768 and not (
        args.backbone == 'dinov3' and not args.dinov3_pretrained and
        args.encoder == 'pca' and args.d_model % 12 == 0
    ):
        parser.error("A non-default width requires custom DINOv3, PCA and a multiple of 12")
    if args.window_stride < 1:
        parser.error("window_stride must be positive")
    if args.use_multi_gpu:
        args.device_ids = [int(i) for i in args.devices.split(',')]
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    # if args.use_gpu and args.use_multi_gpu:
    #     args.devices = args.devices.replace(' ', '')
    #     device_ids = args.devices.split(',')
    #     args.device_ids = [int(id_) for id_ in device_ids]
    #     args.gpu = args.device_ids[0]

    # print('Args in experiment:')
    # print_args(args)
    
    print( 'gpu counts : ' , torch.cuda.device_count())

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        from exp.exp_imputation import Exp_Imputation
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        from exp.exp_anomaly_detection import Exp_Anomaly_Detection
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        from exp.exp_classification import Exp_Classification
        Exp = Exp_Classification
    else:
        Exp = Exp_Long_Term_Forecast
        
    def get_setting(args, ii):
        setting_str = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_gpt{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des, 
            args.gpt_layers,
            ii)
        if getattr(args, 'backbone', 'gpt2') != 'gpt2' or getattr(args, 'encoder', 'pca') != 'pca':
            setting_str += f'_bb{args.backbone}_ec{args.encoder}'
        if args.lora:
            setting_str += '_lora'
        if args.backbone == 'dinov3':
            setting_str += f'_d{args.dinov3_layers}_pre{args.dinov3_pretrained}'
        return setting_str

    maes , mses = [] , []
    if args.bootstrap_eval:
        print('>>>>>>>bootstrap_eval : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format( args.model_id))
        maes_ii = []
        mses_ii = []
        
        # if os.path.exists('./bootstrap/{}_mae.npy'.format(args.model_id)) : 
        #     print(args.model_id, ' has done!!!')
        #     exit()

        for ii in range(args.itr):
            setting = get_setting(args, ii)
            # print(setting)
            # ckpt_dir = '/p/selfdrivingpj/projects_time/LLaTA_thing/checkpoints/'
            # ckpt_dir = './checkpoints/'
            ckpt_dir = os.path.join(args.checkpoints, '')
            os.makedirs('bootstrap', exist_ok=True)
            if not os.path.exists(os.path.join(ckpt_dir + setting, 'checkpoint.pth')):
                print(args.model_id , ii , ' lost!')
                continue
            # else:
            #     print(args.model_id , ' model exists!')
            #     continue
            
            exp = Exp(args)  # set experiments
            maes , mses = exp.bootstraptest(setting , model_dir = os.path.join(ckpt_dir + setting, 'checkpoint.pth'))
            maes_ii.extend(maes)
            mses_ii.extend(mses)
            torch.cuda.empty_cache()
        np.save('./bootstrap/{}_mae.npy'.format(args.model_id) , np.array(maes_ii))
        np.save('./bootstrap/{}_mse.npy'.format(args.model_id) , np.array(mses_ii))
        
        with open('bs_results.txt' , 'a') as f :
            f.write(args.model_id+'\n')
            content = 'mae:{} ,mse:{} \n'.format(round(np.mean(maes_ii) , 5 ) ,round(np.mean(mses_ii) , 5 ) )
            f.write(content)
    else:   
        if args.is_training:    
            for ii in range(args.itr):
                # setting record of experiments
                exp = Exp(args)  # set experiments
                setting = get_setting(args, ii)

                path = os.path.join(args.checkpoints, setting)
                # if os.path.exists('./bootstrap/{}_mae.npy'.format(args.model_id)) : 
                #     print('finished!!')
                #     exit()

                if os.path.exists(path + '/' + 'checkpoint.pth') and not args.resume:
                    print(ii , args.model_id , 'has been finished!')
                    continue
                    
                print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
                exp.train(setting)
                
                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                mae , mse = exp.test(setting ,   ii=ii )
                maes.append(mae)
                mses.append(mse)
                torch.cuda.empty_cache()

            if len(maes) ==0 : exit()
            with open(args.log_fine_name , 'a') as f : 
                f.write(args.model_id + '\n')
                mae = str(round(np.mean(maes), 5))
                mae_std = str(round(np.std(maes), 6))
                mse= str(round(np.mean(mses), 5))
                mse_std = str(round(np.std(mses), 6))
                f.write('mae:{} , mae_std:{} , mse:{} , mse_std:{}\n'.format(mae , mae_std , mse , mse_std))

        else:
            ii = 0
            setting = get_setting(args, ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting, test=1)
            torch.cuda.empty_cache()
