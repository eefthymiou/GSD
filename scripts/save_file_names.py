import os

# Path to the folder you want to read
folder_path = "/home/ubuntu/GSD/data/gaussian_splats/03001627/val/"

# Output text file
output_file = "val_files.txt"

with open(output_file, "w", encoding="utf-8") as f:
    for filename in os.listdir(folder_path):
        if os.path.isfile(os.path.join(folder_path, filename)):
            f.write(filename + "\n")

print(f"All filenames have been written to {output_file}")