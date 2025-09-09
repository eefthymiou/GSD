import os
import numpy as np

def get_raw_file_names(directory, suffix):
    """
    Args:
        directory (str): The path to the directory.
        suffix (str): The file suffix to filter by (e.g., ".npy").

    Returns:
        list: A list of file names without the suffix.
    """
    if not os.path.isdir(directory):
        raise ValueError(f"The specified path is not a directory: {directory}")
    
    raw_file_names = [
        os.path.splitext(file)[0]  # Extract the name without the extension
        for file in os.listdir(directory)  # List all files in the directory
        if file.endswith(suffix)  # Filter by the specified suffix
    ]
    
    return raw_file_names


def np_save_load(pc_path, synset_id=None, uid=None):
    """
    Practically calls np.load on pc_path. 

    Args:
        pc_path (str): Path to the .npy file.
        synset_id (str, optional): Synset ID for the point cloud (category or class identifier).
        uid (str, optional): Unique identifier for the point cloud (e.g., file name or ID).

    Returns:
        np.ndarray: Loaded point cloud array.

    Raises:
        Exception: If the file cannot be loaded, with an optimized error message.
    """
    try:
        return np.load(pc_path)
    except Exception as e:
        message = f"Could not load point cloud from file: {pc_path}\n"
        if synset_id is not None:
            message += f" - Synset ID: {synset_id}\n"
        if uid is not None:
            message += f" - UID: {uid}\n"
        message += f"Error: {str(e)}"
        raise Exception(message)

def save_code_to_conf(conf_dir):
    path = os.path.join(conf_dir, "code")
    os.makedirs(path, exist_ok=True)
    for folder in ["utils", "models", "utils", "datasets"]: 
        os.makedirs(os.path.join(path, folder), exist_ok=True)
        os.system("""cp -r ./{0}/* "{1}" """.format(folder, os.path.join(path, folder)))

    # other files
    os.system("""cp *.py "{}" """.format(path))