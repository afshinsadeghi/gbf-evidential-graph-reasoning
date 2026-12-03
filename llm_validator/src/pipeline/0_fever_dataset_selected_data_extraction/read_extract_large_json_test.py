# orignal location of the files

# short samples: https://huggingface.co/chenxwh/AVeriTeC/tree/main/data
# large real samples: https://huggingface.co/chenxwh/AVeriTeC/tree/main/data_store/knowledge_store
import ijson  # for loading large json files
import json
import os

def load_large_json_incremental(filename, chunk_size=10**6):
    """Loads a large JSON file incrementally."""
    buffer = ''
    count_obj = 0
    with open(filename, 'r') as f:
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
                    count_obj += 1
                    buffer = ''  # Reset buffer after successful parse
                except ijson.common.IncompleteJSONError:
                    # If not a complete JSON object, continue buffering
                    pass
        print(f"Total objects processed: {count_obj}")

def make_subset_of_large_json( json_path, output_path="../data/AveriTec_2024_small_prototype", max_items=3000 ):
    
    
    print("Absolute path:", os.path.abspath(json_path))
    print("Looking for file at:", json_path)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find file at {json_path}")
    list = []
    count = 0
    for i in range(0, 12):
        for item in load_large_json_incremental(json_path+f'/{i}.json'):
            continue_ = False
            for key in item:  
                if key == 'type':  # check if for the key is 'url2text' the value is empty not to conisder it
                    if item['type'] == 'null':
                        print (item)
                        continue_ = True
                        continue
                if key == 'url2text':  # check if for the key is 'url2text' the value is empty not to conisder it
                    #print(item[key])
                    if item['url2text'] == []:
                        #print (item)
                        continue_ = True
                        continue
                        

            if continue_:
                continue
            else:
                count += 1
                list.append(item)
            if count == max_items:
                break
            
            #print(len(list))
        #count += 1
        if count == max_items:
            break

        
        #count += 1
        # Save the JSON object into a new json file
    
    with open(output_path+f'/test_selected_{max_items}.json', 'w') as f:
        for item in list:
            f.write(json.dumps(item) + '\n')
    print(f"Total objects saved: {count}")

# Process the JSON object

if __name__ == "__main__":
    json_path = "llm_validator/data/AVeriTeC_2024/test_11_of_0_499"
    output_path = "llm_validator/data/AveriTec_2024_small_prototype"
    make_subset_of_large_json(json_path, output_path, max_items=15000)
    print("Subset creation completed.")
