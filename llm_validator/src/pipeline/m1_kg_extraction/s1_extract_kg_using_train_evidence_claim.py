import os
import llm_validator.src.pipeline.m1_kg_extraction.utilty.read_dataset_subset_and_make_query_claim_dict as read_dataset_subset_and_make_query_claim_dict
import json

from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_triple import extract_triple
from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_entity_implies import ExtractEntityImplies
from  llm_validator.src.pipeline.m1_kg_extraction.utilty.wikidata_entity_info_extension import WikidataEntityExtention
def extract_and_save_claim(extractor, claim_dic,claim_dic_url, question_dic, i, path_to_save):

    #print("XXX", claim_dic) # is dic of text
    #print("YYY", question_dic) # is dic of sets
    text_i = question_dic[str(i)] #+ claim_list_from_set
    if isinstance(text_i, list):
        text_i = set(text_i)
    if text_i == "":
        text_i = claim_dic[str(i)]
    else:    
        text_i.add(claim_dic[str(i)]) # claim is a string
    text_i = "".join(list(text_i)) # convert to list
    print("text_i[0:30] : ", text_i[0:30]) 
    
    triples_nt_claim_set, entites_list, relations = extractor.extract_and_return_entites_and_triples(text=text_i)   

    triples_nt_claim = extractor.convert_triples_set_to_ntriple(triples_nt_claim_set)
    with open(path_to_save + "/claim_prompt_kg_"+ str(i) + ".nt", "w") as f:
        f.write(triples_nt_claim) 
    url = claim_dic_url.get(str(i),None)
    print("claim url: ", url)
    quad_nt_claim = extractor.convert_triples_set_to_nquads(triples_nt_claim_set, url)
    with open(path_to_save + "/claim_prompt_kg_"+ str(i) + ".nq", "w") as f:
        f.write(quad_nt_claim) 

    imply_extractor = ExtractEntityImplies()
    entity_implications_list = imply_extractor.extract_entity_implies(entites_list)
    print ("entity_implications_list: ", entity_implications_list )
    with open(path_to_save + "/claim_entity_implications_"+ str(i)+ ".json", "w") as f:
        f.write(json.dumps(entity_implications_list, indent=2))
    
    entity_implications_triples = set()
    for enity in entity_implications_list:
        implies = entity_implications_list[enity]
        for imp in implies:
            imp = imp.replace(" ", "_")
            enity = enity.replace(" ", "_")
            triple_ = (enity , "is_a", imp )
            entity_implications_triples.add(triple_)

    wikidata_entity_info = WikidataEntityExtention()
    for entity_ in entites_list:
        entity_wikiinfo_triples_2  = wikidata_entity_info.get_facts_about_entity(entity_, 10)
        if entity_wikiinfo_triples_2 is not None:
            entity_implications_triples.update(entity_wikiinfo_triples_2)
        
    triples_nt_claim_set.update(entity_implications_triples)
    triples_nt_claim = extractor.convert_triples_set_to_ntriple(triples_nt_claim_set)
    with open(path_to_save + "/claim_prompt_extended_kg_"+ str(i) + ".nt", "w") as f:
        f.write(triples_nt_claim)
    
    return triples_nt_claim, entites_list , entity_implications_list


def extract_and_save_answer(extractor, answer_dic,answer_dic_url, i, path_to_save):

    #print("XXX", claim_dic) # is dic of text
    #print("YYY", question_dic) # is dic of sets
    text_i = answer_dic[str(i)] #+ claim_list_from_set
    if isinstance(text_i, list):
        text_i = set(text_i)
    print("answer text_i[0:30] : ", text_i[0:30]) 
    
    triples_nt_answer_set, entites_list, relations = extractor.extract_and_return_entites_and_triples(text=text_i)   

    triples_nt_claim = extractor.convert_triples_set_to_ntriple(triples_nt_answer_set)
    with open(path_to_save + "/answer_prompt_kg_"+ str(i) + ".nt", "w") as f:
        f.write(triples_nt_claim) 
    url =answer_dic_url[str(i)]
    print("answer url: ", url)
    quad_nt_claim = extractor.convert_triples_set_to_nquads(triples_nt_answer_set, url)
    with open(path_to_save + "/answer_prompt_kg_"+ str(i) + ".nq", "w") as f:
        f.write(quad_nt_claim) 

    
    return triples_nt_claim, entites_list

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
    print(claim_dic)

    text_i = question_dic.get(str(i),"")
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

def extract_and_save_gold_evidence(extractor, evidence_list, i, c_evidence_count, path_to_save):
    # this is for testing to sepeate the gold direct answer and indirect responses.
    triples_nt_evidence_set =  set()
    quads_nt_gold_j_all = "" 
    triples_nt_evidence_all =  ""
    entites_list_all = []  
    relations_list_all = []  
    max_LLM_context_window = 4000 # charachters
    print("inside extract_and_save_gold_evidence function")
    if c_evidence_count > len(evidence_list) or c_evidence_count <= 0:
        c_evidence_count = len(evidence_list)

    print(f"Number of document sets is {len(evidence_list)} , considering {c_evidence_count} evidences per claim")
    counter = 0
    for j in range(0, len(evidence_list)): #
        if evidence_list[j]['claim_id'] == str(i):
            url = evidence_list[j]['url']
            print("document type: ", evidence_list[j]['type']) # type of evidence, can be "claim", "background", "gold")
            if evidence_list[j]['type'] != "gold":
                print("ignoring other than gold standard that directly includes the results.")
                continue
            else:
                counter += 1
                if counter > c_evidence_count:
                    print(f"considered {c_evidence_count} evidences, ignoring the rest of the evidence documents for claim {i}")
                    break
            
            text = ''.join(evidence_list[j]['evidence']) #need to limit the text to 4000 characters because the LLM has a limit of 4096 tokens           
            n =  len(text) // max_LLM_context_window 
            print(f" doument parts count is {n} in evidence : {j} for claim {i}")
            if n > 3:
                n = 3     # limiting number of characters per evidence per claim 12000
                print("considering only first 3 parts of the document")
            triples_nt_evidence_set_j = set()
            for k in range(0,n+1):
                print(f"document part {k}, of considered {n} doument parts in evidence {j}")
                min_value = k* max_LLM_context_window - 10
                if min_value < 0:
                    min_value = 0
                max_value = (k+1)*max_LLM_context_window                
                if max_value > len(text):
                    max_value = len(text)
                
                #print(min_value, max_value)
                text_subset = text[min_value : max_value ]
                #print("processing text starting with: ", text_subset[0:30])
                triples_nt_evidence_i, entites_list_, relations_list_ = extractor.extract_and_return_entites_and_triples(text=text_subset)
                entites_list_all.extend(entites_list_)
                relations_list_all.extend(relations_list_)  
                triples_nt_evidence_set.update(triples_nt_evidence_i)
                triples_nt_evidence_set_j.update(triples_nt_evidence_i)
            
            
            print(f"Saving mid result the gold evidence kg for topic {i} doc {j}. ")
            triples_nt_evidence_ = extractor.convert_triples_set_to_ntriple(triples_nt_evidence_set_j)
            
            with open(path_to_save + "/gold_evidence_kg_topic"+ str(i)+"_doc_" + str(j) + ".nt", "w") as f:    
                f.write(triples_nt_evidence_)
            triples_nt_evidence_all = triples_nt_evidence_all + "\n" + triples_nt_evidence_
            
            url = evidence_list[j]['url']
            quads_nt_gold_j = extractor.convert_triples_set_to_nquads(triples_nt_evidence_set_j, url)
            with open(path_to_save + "/gold_evidence_kg_topic"+ str(i)+"_doc_" + str(j) + ".nq", "w") as f:    
                f.write(quads_nt_gold_j)
            quads_nt_gold_j_all = quads_nt_gold_j_all + "\n" + quads_nt_gold_j
            

    with open(path_to_save + "/gold_evidence_kg_topic"+ str(i) + ".nq", "w") as f:    
        f.write(quads_nt_gold_j_all) 
    with open(path_to_save + "/gold_evidence_kg_"+ str(i) + ".nt", "w") as f:    
        f.write(triples_nt_evidence_all)


    return triples_nt_evidence_set , entites_list_all, relations_list_all

def extract_and_save_evidence(extractor, evidence_list, i, c_evidence_count, path_to_save):
    """
    Extract triples from c_evidence_count of evidence documents related to claim i
    Save triples to a file"""

    triples_nt_evidence =  ""
    quad_nt_evidence_all = ""
    triples_nt_evidence_set =  set()
    entites_list = []
    relations = []
    max_LLM_context_window = 4000 # charachters
    print(f"Number of document sets is {len(evidence_list)}, considering {c_evidence_count} evidences per claim")
    if c_evidence_count > len(evidence_list) or c_evidence_count <= 0:
        c_evidence_count = len(evidence_list)
    
    counter = 0
    for j in range(0, len(evidence_list)): #
        if evidence_list[j]['claim_id'] == str(i):
            print(evidence_list[j]['type']) # type of evidence, can be "claim", "background", "gold")
            if evidence_list[j]['type'] == "gold":
                print("ignoring gold standard that directly includes the result for more difficult setting.")
                continue
            else:
                counter += 1
                if counter > c_evidence_count:
                    print(f"considered {c_evidence_count} evidences, ignoring the rest of the evidence documents for claim {i}")
                    break
            text = ''.join(evidence_list[j]['evidence']) #need to limit the text to 4000 characters because the LLM has a limit of 4096 tokens  
            # could be repeated for answer_list[j]['background']         
            n =  len(text) // max_LLM_context_window 
            print(f" document parts {n} in set {j} of {len(evidence_list)} selecting those evidences that have topic number {i}")
            if n > 3:
                n = 3  # considering only 3 first windows so altogheter the first 12000 characters of each documets
                print("considering only first 3 parts of the document")

            triples_nt_evidence_set_j = set()
            for k in range(0,n+1):
                print(f"document part {k}, of considered {n} doument parts in evidence {j}")

                min_value = k* max_LLM_context_window - 10
                if min_value < 0:
                    min_value = 0
                max_value = (k+1)*max_LLM_context_window                
                if max_value > len(text):
                    max_value = len(text)
                
                print(f"document part {k}, of text locations {min_value}, {max_value}")
                text_subset = text[min_value : max_value ]
                print("processing text starting with: ", text_subset[0:30] , "...")
                #print("processing chars of douments:", min_value , max_value)    
                #print("text_subset",text_subset)
                triples_nt_evidence_i, entites_list_, relations_ = extractor.extract_and_return_entites_and_triples(text=text_subset)
                #print("triples_nt_evidence_i: ", triples_nt_evidence_i)
                #triples_nt_evidence = extractor.convert_triples_set_to_ntriple(triples_nt_evidence)
                # triples_nt_evidence = triples_nt_evidence + '\n' +  triples_nt_evidence_i
                entites_list.extend(entites_list_)
                relations.extend(relations_)
                triples_nt_evidence_set.update(triples_nt_evidence_i)
                triples_nt_evidence_set_j.update(triples_nt_evidence_i)
                #print("triples_nt_evidence_set: ", triples_nt_evidence_set)

            print(f"Saving mid result the evidence kg for topic {i} doc {j}. ")
            triples_nt_evidence_ = extractor.convert_triples_set_to_ntriple(triples_nt_evidence_set_j)
            
            with open(path_to_save + "/evidence_kg_topic"+ str(i)+"_doc_" + str(j) + ".nt", "w") as f:    
                f.write(triples_nt_evidence_)
            url = evidence_list[j]['url']
            print("evidence url: ", url)
            quat_nq_evidence_set_j = extractor.convert_triples_set_to_nquads(triples_nt_evidence_set_j, url)
            with open(path_to_save + "/evidence_kg_topic"+ str(i)+"_doc_" + str(j) + ".nq", "w") as f:    
                f.write(quat_nq_evidence_set_j) 
            quad_nt_evidence_all = quad_nt_evidence_all + "\n" + quat_nq_evidence_set_j

    triples_nt_evidence = extractor.convert_triples_set_to_ntriple(triples_nt_evidence_set)
    print("triples_nt_evidence: ", triples_nt_evidence)
    with open(path_to_save + "/evidence_kg_"+ str(i) + ".nt", "w") as f:    
        f.write(triples_nt_evidence)

    with open(path_to_save + "/evidence_kg_"+ str(i) + ".nq", "w") as f:    
        f.write(quad_nt_evidence_all)
    return triples_nt_evidence_set , entites_list, relations


def extract_and_save_dbpedia_links(extractor, entites_list, file_name_prefix , index, path_to_save):
        entity_matches_evidence = {} 
        max_LLM_context_window = 4000 # charachters
        n =  len(entites_list) // max_LLM_context_window 
        print(f"{n} doument parts in link extraction")
        for k in range(0,n):
            entity_matches_evidence_i =extractor.extract_and_return_dbpedia_matches(entites_list)
            entity_matches_evidence.update(entity_matches_evidence_i) # it is a set to avoid dubplicates
        with open(path_to_save + "/" + file_name_prefix + str(index) + ".json", "w") as f:
            f.write(json.dumps(entity_matches_evidence, indent=2))

def run_extract_triple_from_train_evidences_and_query(input, output, index, inline_query, logging = False,  process_query = False , process_evidence = False, c_evidence_count= -1): # c_evidence_count = -1 means all evidence documents are processed
    extractor = extract_triple()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # this data are sample fever data from the short sample of the veritec2024 dataset
    # this dataset does not have several resources per claim in its train set in contrast to the real large veritec2024 dataset
    
    #test_json_path = os.path.join(current_dir,"..","..", "..", "data", "AveriTec_2024_small_prototype", "short_samples", 7"train_selected_3000.json")
    #train_json_path = os.path.join(current_dir,"..", "..", "..", "data", "AveriTec_2024_small_prototype","short_samples",  "train_selected_3000.json")
  
    if input == "":
        path_train = './data/AveriTec_2024_small_prototype/train_selected_3000.json'
    else:
        path_train = input
    if output == "":
        path_to_save_train = "./data/AveriTec_2024_small_prototype/out_kg/train" 
    else:
        path_to_save_train = output
    
    # Check if the directory does not exist
    if not os.path.exists(path_to_save_train):
        # Create the directory
        
        os.makedirs(path_to_save_train)
        if logging:
            print(f"Directory created: {path_to_save_train}")
    else:
        if logging:
            print(f"Directory already exists, and saving extracted triples into it: {path_to_save_train}")

    
    # sample paths
    #path_test = './data/AveriTec_2024_small_prototype/test_selected_3000.json'
    #path_to_save_test = "./data/AveriTec_2024_small_prototype/out_kg/test"  
 
    # this could be replaced to read from other datasets
    print("index: ", index)
    print("path_train: ", path_train)
    claim_dic, claim_dic_url, question_dic, evidence_list, answer_list, answer_dic, answer_dic_url  = read_dataset_subset_and_make_query_claim_dict.read_fever_train_file(path_train, index=index)
    print("claim_dic: ", claim_dic)
    for i in index:
        extract_and_save_answer_list(answer_list, i, path_to_save_train)
        extract_and_save_claim_list(claim_dic,question_dic, i, path_to_save_train)
    #print("claim_dic: ", claim_dic)
    #print("question_dic: ", question_dic)
    #print("answer_list: ", answer_list)
    #exit()
    #claim_dic_test, question_dic_test, evidence_list_test , answer_list_test ,answer_dic, answer_dic_url = read_dataset.read_fever_train_file(path_test)

    #print("claim_dic: ", claim_dic)
    #print("question_dic: ", question_dic)
    #print("answer_list: ", answer_list)

    for i in index:
        prompt_num = i
        print(" Extracting index_num: ", prompt_num)
         # for train set
        if process_query:
            if inline_query:
                question_dic= {'"'+prompt_num +'"' : {inline_query} }
                claim_dic = {'"'+prompt_num +'"' : ""}
            triples_nt_claim, entites_list , entity_implications_list = extract_and_save_claim(extractor, claim_dic, claim_dic_url, question_dic, i, path_to_save_train)
            file_name_prefix = "claim_matched_dbpedia_ent_"
            extract_and_save_dbpedia_links(extractor, entites_list, file_name_prefix, i, path_to_save_train)

            # saving ntriples and nquads for answer                          
            triples_nt_answer, entites_list_answer = extract_and_save_answer(extractor, answer_dic, answer_dic_url, i, path_to_save_train)


        
        print("checking evidence processing flag: ", process_evidence)
        print("c_evidence_count: ", c_evidence_count)
        print("Number of evidence documents in the dataset: ", len(evidence_list))
        
        if process_evidence:
            ## for gold evidence
            triples_nt_evidence_set_gold , entites_list_gold, relations_list_gold = extract_and_save_gold_evidence(extractor, evidence_list,  i, c_evidence_count, path_to_save_train)            
            
            ## for other evidence
            triples_nt_evidence_set , entites_list, relations = extract_and_save_evidence(extractor, evidence_list,  i, c_evidence_count, path_to_save_train)
            
            # if want to save dbpedia links to resource graph:
            file_name_prefix = "evidence_matched_dbpedia_ent_"
            # extract_and_save_dbpedia_links(extractor, entites_list, file_name_prefix, i, path_to_save_train)
        
        # for test set
        #extract_and_save_claim(extractor, claim_dic_test, question_dic_test, i, path_to_save_test)
        #extract_and_save_evidence(extractor, evidence_list_test, i, path_to_save_test)

    #save_claim(extractor, claim_dic, question_dic, 0, path_to_save_train)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("input file name and output file name ")
    parser.add_argument("--input", default="", help="path to the input file", type=str)
    parser.add_argument("--output_dir",default="", help="path to the output dir", type=str)
    parser.add_argument("--read_query", default=False, help="commands processing query or queries", action='store_true')
    parser.add_argument("--inline_query", default="", help="if inline query (claim) is given this is processed instead of queries in the resource files", type=str)
    parser.add_argument("--n",default="0-1", help="defines the from-to range number of (claim)queries to process., answer can be a digit range like 0-10 to precoess 0 to 10 including 10", type=str)
    parser.add_argument("--index", default=None, nargs="+", help="list of row indices in the tabular db to process, e.g., --index 0 1 2 3", type=int)
    parser.add_argument("--read_evidence",default=False, help="commands processing base documents", action='store_true')
    parser.add_argument("--evidence_count", default=5, help="if read_evidence is enabled, number of evidence documents to consider per claim, 0 means all evidence documents are considered", type=int) # -1 means all evidence documents are considered


    
    args = parser.parse_args()

    if args.read_query is False and args.read_evidence is False:
        print("at least one of --query or --evidence processing command must be given")
        exit()
    
    if args.inline_query != "":
       args.n = "0-1"

    range_ = args.n.split("-")
    index = []

    if len(range_) > 1 and args.index is None:
        index_start = range_[0]
        index_end = range_[1]
        print(f"processing evidence and claim(query) index {index_start} to {index_end}.")
        index = list(range(int(index_start),int(index_end)+1))
    
    if args.index:
        print(f"Processing claims with indices: {args.index}")
        index = [int(i) for i in args.index]
        print(f"Processing claims with indices: {index}")
    else:
        print("number of queries (claims) to process given by --n must be a positive number and be a range seprated by - , e.g., 0-10")
        exit()

    
    # for example index = [0,1,2,3]   # expected output: for this 4 claims, or  index = [0,1,2,3,4,5,6,7,8,9]  
    run_extract_triple_from_train_evidences_and_query(input= args.input, output=args.output_dir, index=index,inline_query= args.inline_query , process_query= args.read_query,process_evidence= args.read_evidence,c_evidence_count= args.evidence_count)