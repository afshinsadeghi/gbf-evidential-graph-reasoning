# orignal location of the files

# short samples: https://huggingface.co/chenxwh/AVeriTeC/tree/main/data
# large real samples: https://huggingface.co/chenxwh/AVeriTeC/tree/main/data_store/knowledge_store
import ijson  # for loading large json files
import json
import os
import argparse


def load_large_json_incremental(filename, chunk_size=10**6):
    """Loads a large JSON file incrementally."""
    buffer = ''
    count = 0
    with open(filename, 'r', encoding = "ISO-8859-1") as f: #encoding="utf-8")
        while True:
            data = f.readlines(chunk_size)
            if not data:
                break
            for line in data:
                buffer += line
                # Check if the buffer ends with a complete JSON object
                try:
                    json_obj = ijson.items(buffer, '')
                
                    yield from json_obj
                    count += 1
                    buffer = ''  # Reset buffer after successful parse
                except ijson.common.IncompleteJSONError:
                    # If not a complete JSON object, continue buffering
                    pass
        print(f"Total objects processed: {count} from {filename}")


def make_subset_of_large_json(json_path, output_path, max_items=12000):
    """
    Reads a large JSON file and saves a subset of it to a new file.
    
    Parameters:
        json_path (str): Path to the input JSON file.
        output_path (str): Path to save the output JSON file.
        max_items (int): Maximum number of items to save in the output file.
    """

    print("Absolute path:", os.path.abspath(json_path))

    print("Looking for file at:", json_path)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find file at {json_path}")
    
    count = 0
    # get range json files in the directory

    filename_arr = next(os.walk(json_path))[2]
    filename_arr = sorted(filename_arr)

    # Check if the directory does not exist
    if not os.path.exists(output_path):
        # Create the directory
        os.makedirs(output_path)
        print(f"Directory created: {output_path}")
    else:
        print(f"Directory already exists and saving dictionary files into it: {output_path}")

    # Stream write to file instead of loading into memory
    with open(output_path+f'/train_selected.json', 'w') as f:
        for filename in filename_arr:
            for item in load_large_json_incremental(json_path+f'/{filename}'):
                continue_ = False
                for key in item:  
                    if key == 'url2text':  # check if for the key is 'url2text' the value is empty not to conisder it
                        if item['url2text'] == []:
                            continue_ = True
                            continue
                        
                if continue_:
                    continue
                else:    
                    f.write(json.dumps(item) + '\n')  # Write immediately instead of appending to list
                    count += 1
                if count == max_items:
                    break
            if count == max_items:
                break

    print(f"Total saved processed: {count}")

if __name__ == "__main__":
    #json_path = "llm_validator/data/AVeriTeC_2024/train_11_of_0_999"
    #output_path = "llm_validator/data/AveriTec_2024_small_prototype"

    parser = argparse.ArgumentParser("input file name and output file name, it create subset of large JSON file ")
    parser.add_argument("--input", default="", help="path to the input file", type=str)
    parser.add_argument("--output", default="", help="path to the output file", type=str)
    parser.add_argument("--max_items", default=12000, help="max number of itemst to select", type=int)
    args = parser.parse_args()
    
    make_subset_of_large_json(json_path= args.input, output_path=args.output, max_items=args.max_items )
    print("Subset creation completed.")

    # example: python -m llm_validator.src.pipeline.0_fever_dataset_selected_data_extraction.read_extract_large_json_train  --input  llm_validator/data/AVeriTeC_2024/train_0_999 --output llm_validator/data/AveriTec_selected100000 --max_items 100000
