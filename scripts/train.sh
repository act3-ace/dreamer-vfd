#!/bin/bash

# Configure Experiment Assay
algo="dreamer_vfd"
exp="dreamer_vfd_inspection"
seeds=("123" "456" "789")
task_config_file="dreamer_vfd/configs/reward/inspection.csv"

# Read the reward config file line by line
while IFS=',' read -r inspection fuel success max_dist crash
do
    # Skip the header line
    if [ "$inspection" != "inspection" ]; then
        for seed in ${seeds[@]}; 
        do
            # crash=$(echo "$string" | sed 's/^[ \t]*//;s/[ \t]*$//')
            python_cmd="python -m dreamer_vfd algo=$algo exp=$exp seed=$seed \
            env.component_reward_config.inspection_reward.scale=$inspection \
            env.component_reward_config.fuel_reward.scale=$fuel \
            env.component_reward_config.success_reward.scale=$success \
            env.component_reward_config.max_dist_reward.scale=$max_dist \
            env.component_reward_config.crash_reward.scale=${crash:0:15}"
            # echo $python_cmd
            eval $python_cmd
        done
    fi
done < "$task_config_file"
