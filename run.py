import os
import subprocess
import time
# --- 1. Configure all your experiments here ---
itr = 1                 
use_nohup = False        
num_workers = 0           
# -- GPU allocation --
gpus = {
    "ETTh2": 0,
    "ETTm1": 0,
    "Electricity": 0,
    "traffic": 0,
    "weather": 0,
    "exchange_rate": 0,
}
# main_models = ['DLinear', 'FITS', 'FSNet', 'iTransformer', 'NSTransformer', 'OneNet', 'PatchTST',  ]
datasets =  [
            "Electricity", 
            "ETTm1", 
            "ETTh2", 
            "Traffic",
            "Exchange", 
            "Weather",
            ]
pred_lens = [24,48,96] #pred_lens = [24, 48, 96] 
# --- 2. Repeat and execute all the experiments ---
for data in datasets:
    for pred_len in pred_lens:
        experiments = [
            {# FSNet

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "FSNet",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"FSNet/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"FSNet/{data}_trainerMyFramework",

                "comment": "My_Three_Stream_Framework_Test"
            },  
            {# OneNet

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "OneNet",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"OneNet/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"OneNet/{data}_trainerMyFramework",

                "comment": "My_Three_Stream_Framework_Test"
            },   
            {# iTransformer

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "iTransformer",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"iTransformer/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"iTransformer/{data}_trainerMyFramework",

                "comment": "My_Three_Stream_Framework_Test"
            },    
            {# NSTransformer

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "NSTransformer",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt":f"NSTransformer/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"NSTransformer/{data}_trainerMyFramework",
            
                "comment": "My_Three_Stream_Framework_Test"
            },   
            {# PatchTST
                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "PatchTST",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"PatchTST/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"PatchTST/{data}_trainerMyFramework",

                "comment": "My_Three_Stream_Framework_Test"
            },
            {# FITS

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "FITS",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"FITS/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"FITS/{data}_trainerMyFramework",
                
                "comment": "My_Three_Stream_Framework_Test"
            },   
            {# DLinear

                "data": data,
                "pred_len": pred_len,
                
                "y_model_main": "DLinear",
                "y_model_gating": "GatingNet",
                "y_model_future": "FutureStream",
                
                "y_opt": f"DLinear/my_framework_opts_{data}",
                
                "y_trainer_path": "three_stream",
                "y_trainer": "trainerMyFramework",
                "y_trainer_yaml": f"DLinear/{data}_trainerMyFramework",
                
                "comment": "My_Three_Stream_Framework_Test"
            },  
        ]
        for exp_config in experiments:
            # -- Build command line --
            
            # a. Specified GPU
            gpu_to_use = gpus.get(exp_config["data"], 0) # GPU 0
            command = f"CUDA_VISIBLE_DEVICES={gpu_to_use} "
            command = f" "
            
            if use_nohup:
                command += "nohup "
                
            # b. The main command of Python
            command += f"python -u src/main.py "
            
            # c. Add parameters
            command += f"--data {exp_config['data']} "
            command += f"--pred_len {exp_config['pred_len']} "
            command += f"--itr {itr} "
            command += f"--num_workers {num_workers} "
            command +=f"--y_trainer_yaml {exp_config.get('y_trainer_yaml')} "
            command += f"--y_model_main {exp_config.get('y_model_main')} "
            if exp_config.get('y_model_gating'):
                command += f"--y_model_gating {exp_config.get('y_model_gating')} "
            if exp_config.get('y_model_future'):
                command += f"--y_model_future {exp_config.get('y_model_future')} "

                
            command += f"--y_opt {exp_config.get('y_opt')} "
            command += f"--y_trainer_path {exp_config.get('y_trainer_path')} "
            command += f"--y_trainer {exp_config.get('y_trainer')} "
            command += f"--comments '{exp_config.get('comment')}' "

            # d. Handle the log output that runs in the background
            if use_nohup:
                log_folder = f"./logs/run_logs/"
                os.makedirs(log_folder, exist_ok=True)
                log_file = f"{log_folder}{exp_config.get('comment')}_{exp_config['data']}_p{exp_config['pred_len']}.log"
                command += f"> {log_file} 2>&1 &"
            
            # -- Print and execute the command --
            print("="*80)
            print(f"EXECUTING COMMAND:\n{command}")
            print("="*80)
            
            subprocess.run(command, shell=True)
            time.sleep(10)