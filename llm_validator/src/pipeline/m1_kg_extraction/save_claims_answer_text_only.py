import os
import llm_validator.src.pipeline.m1_kg_extraction.utilty.read_dataset_subset_and_make_query_claim_dict as read_dataset_subset_and_make_query_claim_dict
import json

from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_triple import extract_triple
from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_entity_implies import ExtractEntityImplies
from  llm_validator.src.pipeline.m1_kg_extraction.utilty.wikidata_entity_info_extension import WikidataEntityExtention

def extract_and_save_answer_list(answer_list, i, path_to_save):

    print("len ansdwer list" , len(answer_list))
    for j in range(len(answer_list)-1, -1, -1): # going through all answers to find the one related to claim i and exist on the first find
        #print("checking answer for claim ", i, " with answer claim_id: ", answer_list[j]['claim_id'])
        #print("answer_list[j]['result'][0:30]: ", answer_list[j]['claim_id'], answer_list[j]['result'][0:10])
        if str(answer_list[j]['claim_id']) == str(i):
            #print("sample answer:",answer_list[j]['result'][0:30] )
            # saving the expected answer for this claim
            print("saving expected answer for claim ", i)
            print(answer_list[j]["result"]) 
            with open(path_to_save + "/expected_answer_"+ str(i) + ".txt", "w") as f:
                f.write(answer_list[j]["result"]) 
            return
    return

def extract_and_save_claim_list(claim_dic, question_dic, i, path_to_save):
    print("len claim claim_dic" , len(claim_dic.items()))
    
    text_i = question_dic[str(i),""]
    if isinstance(text_i, list):
        text_i = set(text_i)
    if text_i == "":
        text_i = claim_dic[str(i)]
    else:    
        text_i.add(claim_dic[str(i)]) # claim is a string
    text_i = "".join(list(text_i)) # convert to list
    
    with open(path_to_save + "/claim_"+ str(i) + ".txt", "w") as f:
        f.write(text_i) 
    return

def run_extract_triple_from_train_evidences_and_query(input, output, index):
    extractor = extract_triple()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path_train = input
    path_to_save_train = output
    claim_dic, claim_dic_url, question_dic, evidence_list, answer_list, answer_dic, answer_dic_url  = read_dataset_subset_and_make_query_claim_dict.read_fever_train_file(path_train)
    for i in index:
        extract_and_save_answer_list(answer_list, i, path_to_save_train)
        extract_and_save_claim_list(claim_dic,question_dic, i, path_to_save_train)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("input file name and output file name ")
    parser.add_argument("--input", default="", help="path to the input file", type=str)
    parser.add_argument("--output_dir",default="", help="path to the output dir", type=str)
    parser.add_argument("--n",default="0-1", help="defines the from-to range number of (claim)queries to process., answer can be a digit range like 0-10 to precoess 0 to 10 including 10", type=str)

    
    args = parser.parse_args()

    if args.read_query is False and args.read_evidence is False:
        print("at least one of --query or --evidence processing command must be given")
        exit()
    
    if args.inline_query != "":
       args.n = "0-1"

    range_ = args.n.split("-")

    if len(range_) > 1:
        index_start = range_[0]
        index_end = range_[1]
        print(f"processing evidence and claim(query) index {index_start} to {index_end}.")
        index = list(range(int(index_start),int(index_end)+1))
    else:
        print("number of queries (claims) to process given by --n must be a positive number")
        exit()

    
    # for example index = [0,1,2,3]   # expected output: for this 4 claims, or  index = [0,1,2,3,4,5,6,7,8,9]  
    run_extract_triple_from_train_evidences_and_query(input= args.input, output=args.output_dir, index=index)