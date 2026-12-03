# this file reads large json files and saves claim result and evidence into dictionary. It is being used in file s1_extract_kg_using_train_evidence_claim

import ijson  # for loading large json files
import json
import os
import pandas as pd
def load_large_json_incremental(filename, chunk_size=10**6):
    """Loads a large JSON file incrementally."""
    buffer = ''
    count_obj = 0
    continue_ = True
    with open(filename, 'r') as f:
        while continue_:
            try:
                data = f.readlines(chunk_size)
            except Exception as e:
                print("Error reading file in load_large_json_incremental, error is: ", e)
                raise e
            if not data or data == "" or data is None or data == "\n" or len(data) == 0:
                print("Finished loading JSON file. Total objects loaded: ", count_obj, ". Apparently reached end of file or empty file.")
                #yield from ijson.items(buffer, '')
                continue_ = False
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
                    print("skipping on incomplete JSON object error, current buffer size: ", len(buffer), "current object count: ", count_obj)
                    #continue
                    pass
        print("Finished loading JSON file. Total objects loaded: ", count_obj)
                    
        print(f"Total objects processed: {count_obj}")

def read_fever_train_file(json_path, index = None):
    """
    Reads a JSON file and returns its content.
    
    Parameters:
        json_path (str): The path to the JSON file.
        
    Returns:
        list: The content of the JSON file.
    """
    print("Looking for file at:", json_path)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find file at {json_path}")


    claim_dic_url = {}
    question_dic = {}
    claim_dic = {}
    answer_list = []
    answer_dic = {}
    answer_dic_url = {}
    evidence = []
    count = 0
    other_types = set()
    
    # Convert index to set for O(1) lookup instead of O(n) range check
    index_set = None
    if index is not None:
        index_set = set(str(id) for id in index)
        remaining_ids = index_set.copy()  # Track which IDs we still need to find
        print(f"Looking for {len(index_set)} specific claim_ids: {sorted(index_set)[:10]}{'...' if len(index_set) > 10 else ''}")
    
    #df = pd.DataFrame(columns=['id', 'claim', 'evidence', ''])
    for item in load_large_json_incremental(json_path):
        if count % 1000 == 0:
            print("Processing json item with claim_id: ", item.get('claim_id', 'N/A'), "current count: ", count)
        if item is None:
            print("Warning: None item found in JSON file, skipping this item. Also may indicate end of file. Total objects processed: ", count)
        continue_ = False
        count += 1
        
        # Skip items not in our index set (if index is specified)
        if index_set is not None:
            if 'claim_id' not in item:
                print("Warning: claim_id not found in item, skipping this item. Total objects processed: ", count)
                continue
            
            # Check if this claim_id is one we need
            if item['claim_id'] not in index_set:
                continue  # Skip items we don't need
            
            # Track that we found this ID
            if item['claim_id'] in remaining_ids:
                print(f"Found needed claim_id: {item['claim_id']} ({len(remaining_ids)} remaining)")
        else:
            print("No index specified, processing all items in the JSON file.")
            

        for key in item:
            if key == 'type':  
                if item['type'] == 'question': # to be added:  or item['type'] == 'question_duplicate':
                    #print (item)
                    if question_dic.get(item["claim_id"], None) is None:
                        #print("sample question:",item['query'] )
                        set_=set()  #claim related question
                        set_.add(item['query'])
                        question_dic[item["claim_id"]] = set_
                    else:
                        #print("sample question:",item['query'] )
                        set_ =  question_dic[item["claim_id"]]
                        set_.add(item['query'])
                        question_dic[item["claim_id"]] = set_ 
                elif item['type'] == 'claim':
                     # data in query
                    #print("in type claim sample claim:",item['query'] )
                    if claim_dic.get(item["claim_id"], None) is None or claim_dic[item["claim_id"]] == "_" or claim_dic[item["claim_id"]] == " _" or claim_dic[item["claim_id"]] == "":
                        claim_dic [item["claim_id"]] =  item['query']  #claim related question
                        claim_dic_url[item["claim_id"]] =  item['url']
                        #continue # only go through the first claim type for each claim_id, if there are multiple claim types for a claim_id, we only take the first one, because they are usually duplicates and we want to avoid duplicates in the claim_dic
                        print("++ type claim sample claim:",item['query'] )
                    #else:
                    #    #print(".. type claim sample claim:",item['query'],claim_dic.get(item["claim_id"], None))

                elif item['type'] == 'claim+question':
                    # data in query
                    if claim_dic.get(item["claim_id"], None) is None or claim_dic[item["claim_id"]] == "_" or claim_dic[item["claim_id"]] == " _" or  claim_dic[item["claim_id"]] == "" or claim_dic[item["claim_id"]] == " ":
                        claim_dic [item["claim_id"]] = item['query']  #claim related question
                        claim_dic_url[item["claim_id"]] = item['url']
                        #print("sample claim:",item['query'] )
                        print("++ type claim+question sample claim:",item['query'] )
                elif item['type'] == "question_duplicate":
                    # data in query
                    if claim_dic.get(item["claim_id"], None) is None or claim_dic[item["claim_id"]] == "_" or claim_dic[item["claim_id"]] == " _" or  claim_dic[item["claim_id"]] == "" or claim_dic[item["claim_id"]] == " ":
                        claim_dic [item["claim_id"]] = item['query']  #claim related question
                        claim_dic_url[item["claim_id"]] = item['url']
                        #print("sample claim:",item['query'] )
                        print("++ type question_duplicate sample claim:",item['query'] )

                elif item['type'] == 'answer':
                    if answer_dic.get(item["claim_id"], None) is None or answer_dic.get(item["claim_id"], None) == "_" or answer_dic.get(item["claim_id"], None) == " _" or answer_dic.get(item["claim_id"], None) == "" or answer_dic.get(item["claim_id"], None) == " " :
                        if item['query'] == "No answer could be found.":
                            print("Warning: answer type with no answer, skipping this item")
                            continue_ = True
                        elif item['query'] == "" or item['query'] == "_" or item['query'] == " _" or item['query'] == " ":
                            #print("Warning: answer type with no answer, skipping this item")
                            continue_ = True
                        else:
                            answer_dic[item["claim_id"]] = item['query']  #claim related asnwer
                            answer_dic_url[item["claim_id"]] = item['url']
                            answer_list.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query'], "url": item['url']})  # item['url2text'] is irelevant here, has too much irrelevant data
                            print ("++ type answer:",item['query'] , "for claim_id:", item["claim_id"])
                    #else:
                        #print (".. type answer already exists:",item['query'], answer_dic.get(item["claim_id"], None) )
                elif item['type'] == 'gold':
                    if item['url2text'] is None or item['url2text'] == "_" or item['url2text'] == " _" or item['url2text'] == " ":
                        continue_ = True
                    else:
                        evidence.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query'], "evidence": item['url2text'], "url": item['url']}) 
                        print ("++ type gold:" , "for claim_id:", item["claim_id"]) # , item['url2text'][0:1] 
                    #answer_list.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query']})
                    print("sample gold:",item['url2text'][0:3])
                elif item['type'] == 'background':
                    if item['url2text'] is None or item['url2text'] == "_" or item['url2text'] == " _" or item['url2text'] == " ":
                        #print("Warning: gold type with no url2text, skipping this item")
                        continue_ = True
                    else:
                        evidence.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query'], "evidence": item['url2text'], "url": item['url']}) 
                        print ("++ type evidence:"  , "for claim_id:", item["claim_id"]) #, item['url2text'][0:1]
                #    #answer_list.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query']})
                        #print("sample background:",item['url2text'][0:3])
                
                #elif item['type'] == 'most_similar':
                #    answer_list.append({"claim_id": item['claim_id'], "type": item['type'], "result" : item['query'], "evidence": item['url2text'], "url": item['url']})  #data in url2text
                #    print("sample most_similar:",item['url2text'][0:3])
                #elif item['type'] == 'background':
                #    answer_list.append({"claim_id": item['claim_id'],"type": item['type'],  "result" : item['query'], "evidence": item['url2text'], "url": item['url']})  #data in url2text
                #    print("sample background:",item['url2text'][0:3])

                else:
                    other_types.add(item['type'])
        
        # If no claim_dic entry for this claim_id, create one
        if item['claim_id'] not in claim_dic and 'query' in item:
            claim_dic[item['claim_id']] = item['query']

        if item['claim_id'] not in answer_dic_url:
            answer_dic_url[item['claim_id']] = ""
        if item['claim_id'] not in answer_dic:
            answer_dic[item['claim_id']] = ""
        
        # If no question_dic entry for this claim_id, create one
        if item['claim_id'] not in question_dic and 'query' in item:
            set_ = set()
            set_.add(item['query'])
            question_dic[item['claim_id']] = set_
        
        # If no evidence entry for this claim_id, create one
        #if 'url2text' in item and item['url2text']:
        #    evidence.append({"claim_id": item['claim_id'], "type": item.get('type', 'gold'), "result": item.get('query', ''), "evidence": item['url2text'], "url": item.get('url', '')})
        #    answer_list.append({"claim_id": item['claim_id'], "type": item.get('type', 'gold'), "result": item.get('query', '')})
        
        # Early termination: if we've found all needed claim_ids, stop scanning
        if index_set is not None and item['claim_id'] in remaining_ids:
            # Check if we have all required data for this claim_id
            has_claim = item['claim_id'] in claim_dic
            has_evidence = any(e['claim_id'] == item['claim_id'] for e in evidence)
            
            if has_claim and has_evidence:
                print(f"At least one evidence entry is collected for claim_id {item['claim_id']}. {len(remaining_ids)} IDs remaining.")
                # not removing from remaining_ids here, because for one claim id there can be multiple evidence entries, so we need to keep checking until we have at least one evidence entry for each claim_id
    print("other_types that are not included: ", other_types)
    if index_set is not None and remaining_ids.intersection(claim_dic.keys()) != index_set:
        print(f"WARNING: Could not find complete data for {len(remaining_ids)} claim_ids: {sorted(remaining_ids)}")
    directory_path = os.path.dirname(json_path) + '/'


    # for dictionaries
    combined_path = os.path.join(directory_path, 'p1_dic/')
    index_list = sorted(list(index_set)) if index_set is not None else []
    index_str = "_".join(index_list) if index_list else "_all"
    if not os.path.exists(combined_path):
        # Create the directory
        os.makedirs(combined_path)
        print(f"Directory created: {combined_path}")
    else:
        print(f"Directory already exists: {combined_path}")

    with open(os.path.join(combined_path, f"claim_dic_{index_str}.json"), "w") as f:
        f.write(json.dumps(claim_dic, indent=2))
    
    with open(os.path.join(combined_path, f"question_set_{index_str}.json"), "w") as f:
        f.write(json.dumps(question_dic, indent=2, default=serialize_sets))
    with open(os.path.join(combined_path, f"evidence_list_{index_str}.json"), "w") as f:        
        evidence_list_json = json.dumps(evidence, indent=2, default=serialize_sets)
        f.write(evidence_list_json)
    with open(os.path.join(combined_path, f"answer_list_{index_str}.json"), "w") as f:
        answer_list_json = json.dumps(answer_list, indent=2, default=serialize_sets)
        f.write(answer_list_json)


    return claim_dic, claim_dic_url, question_dic, evidence, answer_list, answer_dic, answer_dic_url


def serialize_sets(obj):
    if isinstance(obj, set):
        return list(obj)

    return obj

# this file is used in 
# for testing:
if __name__ == "__main__":
    # Example usage
    #input_path = './data/AveriTec_2024_small_prototype/train_selected_3000.json'
    #output_path = "./data/AveriTec_2024_small_prototype/out_kg/"
    print("Reading AVeriTeC_2024 train file and generating question_set.txt answer_list.txt claim_dic.txt")
    print("example run")
    import argparse

    parser = argparse.ArgumentParser("input file name and output file name ")
    parser.add_argument("--input_path", default="", help="path to the input file", type=str)
    parser.add_argument("--output_path",default="", help="path to the output dir", type=str)
    args = parser.parse_args()
    if args.input_path == "" or args.output_path == "":
        print("--input_path and --output_path must be given")
        exit()
        
    claim_dic, claim_dic_url, question_dic, evidence, answer_list,answer_dic, answer_dic_url = (args.input_path)
    with open(args.output_path +"claim_dic.txt", "w") as f:
        f.write(json.dumps(claim_dic, indent=2))
    
    with open(args.output_path +"question_set.txt", "w") as f:
        f.write(json.dumps(question_dic, indent=2, default=serialize_sets))
    with open(args.output_path +"answer_list.txt", "w") as f:
        answer_list_json = json.dumps(answer_list, indent=2, default=serialize_sets)
        f.write(answer_list_json)

    logging = False
    if logging:
        print("claim_dic: ", claim_dic)

        print("question_dic 0", question_dic['0'])
        print("claim_id 0", answer_list[0]['claim_id'])
        print("result 0" ,answer_list[0]['result'])
        print("evidence 0",answer_list[0]['evidence'][0]) # is a list of text strings
        #print("background 0",answer_list[0]['background'][0])

        print("url 0" , answer_list[0]['url'])

        print(question_dic['1'])
        print(answer_list[1]['claim_id'])
        print(answer_list[1]['result'])
        print(answer_list[1]['evidence'][0]) # is a list of text strings
        #print(answer_list[1]['background'][0])
        print(answer_list[1]['url'])
        #print(question_dic)
        #print(answer_list)

#question_dic,evidence, answer_list, answer_dic, answer_dic_url  =read_fever_train_file('./data/AveriTec_2024_small_prototype/train_selected_3000.json')
