import os
import subprocess
import time
# --- 1. Configure all your BL experiments here ---

# -- Experimental setup --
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
datasets =  [ "ETTh2", "Electricity", "ETTm1", "Traffic", "Exchange", "Weather",]

pred_lens = [96] 

# --- 2. Loop through and execute all the BL experiments ---
for data in datasets:
    for pred_len in pred_lens:
        experiments = [
        {# PatchTST
            "data": data,
            "pred_len": pred_len,
            "y_model_main": "PatchTST",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/PatchTST/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },
        {# OneNet

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "OneNet",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/OneNet/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },   
        {# iTransformer

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "iTransformer",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/iTransformer/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },    
        {# NSTransformer

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "NSTransformer",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/NSTransformer/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },   
        {# FSNet

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "FSNet",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/FSNet/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },  
        {# FITS

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "FITS",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/FITS/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },   
        {# DLinear

            "data": data,
            "pred_len": pred_len,
            
            "y_model_main": "DLinear",
            "y_model_gating": "None",
            "y_model_future": "None",
            
            "y_opt": f"batch_learning/DLinear/{data}", 
            
            "y_trainer_path": "baselines",
            "y_trainer": "trainerBatchOnly",
            "y_trainer_yaml": "trainerBatchOnly",
            
            "comment": "Baseline_Batch_Learning"
        },  
    ]
        for exp_config in experiments:
            
            # -- Build command line  --
            
            # a. Specified GPU
            print(exp_config["pred_len"])
            gpu_to_use = gpus.get(exp_config["data"], 0) 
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