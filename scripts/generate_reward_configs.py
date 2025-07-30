import csv
import random


def generate_random_csv(column_names, num_rows, output_file='output.csv', negative=False):
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        # Write the header
        writer.writerow(column_names)
        
        for _ in range(num_rows):
            row = []
            for column in column_names:
                # Generate random values between 0 and 3
                if negative:
                    sign = 1.0 if random.random() >= 0.5 else -1.0
                else:
                    sign = 1.0
                value = random.random() * 3.0
                row.append(sign * value)
            writer.writerow(row)
    
    print(f"CSV file '{output_file}' with {num_rows} rows generated successfully.")

# Define the reward terms to generate random values for 3DoF Inspection w OOB:
column_names = ['inspection', 'fuel', 'success', 'max_dist', 'crash']
output_file = "../dreamer_vfd/configs/reward/inspection_oob_negatives.csv"

# # Define the reward terms to generate random values for 3DoF Docking:
# column_names = [
#     'distance_pivot', 
#     'delta_v', 
#     'velocity_constraint', 
#     'docking_success', 
#     'timeout',
#     'crash',
#     'out_of_bounds'
# ]
# output_file = "../dreamer_vfd/configs/reward/docking_negatives.csv"

num_rows = 50

generate_random_csv(column_names, num_rows, output_file=output_file, negative=True)
