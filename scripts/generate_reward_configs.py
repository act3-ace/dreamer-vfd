import csv
import random


def generate_random_csv(column_names, num_rows, output_file='output.csv'):
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        # Write the header
        writer.writerow(column_names)
        
        for _ in range(num_rows):
            row = []
            for column in column_names:
                # Generate random values between 0 and 3
                row.append(random.random() * 3)
            writer.writerow(row)
    
    print(f"CSV file '{output_file}' with {num_rows} rows generated successfully.")

# Define the reward terms to generate random values for (env specific)
column_names = ['inspection', 'fuel', 'success', 'max_dist', 'crash']
# output_file = "../dreamer_vfd/configs/exp/dreamer_vfd_inspection.yaml"
num_rows = 50

generate_random_csv(column_names, num_rows)
