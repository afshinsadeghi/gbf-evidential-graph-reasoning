import os
import pandas as pd
import json
import sys

# Add the project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

# Now import the modules
from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_triple import extract_triple
from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_entity_implies import ExtractEntityImplies
from llm_validator.src.pipeline.m1_kg_extraction.utilty.wikidata_entity_info_extension import WikidataEntityExtention

def read_pubhealth_tsv_file(tsv_path):
    """
    Reads a TSV file and returns its content as a pandas DataFrame.
    
    Parameters:
        tsv_path (str): The path to the TSV file.
        
    Returns:
        DataFrame: The content of the TSV file.
    """
    print("Looking for file at:", tsv_path)
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"Could not find file at {tsv_path}")

    # Read the TSV file
    df = pd.read_csv(tsv_path, sep='\t')
    
    # Print the first few rows to debug
    print("First few rows of the dataframe:")
    print(df.head())
    print("Column names:", df.columns.tolist())
    
    # Convert to dictionaries for compatibility with existing code
    claim_dic = {}
    claim_dic_url = {}
    answer_dic = {}
    explanation_dic = {}
    main_text_dic = {}
    claim_id_index = {}
    
    for i_int, row in df.iterrows():
        # Skip the header row if it was included in the data
        if isinstance(row['claim_id'], str) and row['claim_id'] == 'claim_id':
            continue
        i_ = str(i_int)
        claim_id = str(row['claim_id'])
        claim_id_index[i_] = claim_id 
        claim_dic[i_] = row['claim']
        claim_dic_url[i_] = row.get('sources', '')  # Use sources as URL if available
        answer_dic[i_] = row['label']  # Use label as the answer
        

        # Extract explanation and main_text if available
        if 'explanation' in row and not pd.isna(row['explanation']):
            explanation_dic[i_] = row['explanation']
        else:
            explanation_dic[i_] = ""
            
        if 'main_text' in row and not pd.isna(row['main_text']):
            main_text_dic[i_] = row['main_text']
        else:
            main_text_dic[i_] = ""
    
    # Print the keys to debug
    print("number of Claim IDs in the dictionary:", len(claim_id_index))
    
    return claim_dic, claim_dic_url, answer_dic, explanation_dic, main_text_dic, claim_id_index


def extract_and_save_document_kg(extractor, text, prefix, i, path_to_save, url=None):
    """
    Extract triples from document text and save them to files.
    
    Parameters:
        extractor: The triple extractor object
        text: The text to extract triples from
        prefix: The prefix for the output files (e.g., 'claim', 'explanation')
        i: The claim ID
        path_to_save: Path to save the output files
        url: The URL to use for the nquads file (optional)
    """
    if not text or text.strip() == "":
        print(f"No {prefix} text for claim {i}, skipping knowledge graph extraction.")
        return None, [], {}
        
    print(f"{prefix} text[0:30] : {text[0:30]}") 
    
    triples_nt_set, entites_list, relations = extractor.extract_and_return_entites_and_triples(text=text)   

    triples_nt = extractor.convert_triples_set_to_ntriple(triples_nt_set)
    with open(path_to_save + f"/{prefix}_kg_{i}.nt", "w") as f:
        f.write(triples_nt) 
    
    # Use the URL from the sources column if available
    if url and url.strip():
        print(f"{prefix} url: {url}")
        quad_nt = extractor.convert_triples_set_to_nquads(triples_nt_set, url)
    else:
        print(f"No URL available for {prefix} {i}, using a default URL.")
        # Use a default URL if none is provided
        default_url = ""
        quad_nt = extractor.convert_triples_set_to_nquads(triples_nt_set, default_url)
        
    with open(path_to_save + f"/{prefix}_kg_{i}.nq", "w") as f:
        f.write(quad_nt) 
    
    return triples_nt, entites_list, relations

def extract_and_save_claim_kg(extractor, text, prefix, i, path_to_save, url=None):
    """
    Extract triples from text and save them to files.
    
    Parameters:
        extractor: The triple extractor object
        text: The text to extract triples from
        prefix: The prefix for the output files (e.g., 'claim', 'explanation')
        i: The claim ID
        path_to_save: Path to save the output files
        url: The URL to use for the nquads file (optional)
    """
    if not text or text.strip() == "":
        print(f"No {prefix} text for claim {i}, skipping knowledge graph extraction.")
        return None, [], {}
        
    print(f"{prefix} text[0:30] : {text[0:30]}") 
    
    triples_nt_set, entites_list, relations = extractor.extract_and_return_entites_and_triples(text=text)   
    triples_nt = extractor.convert_triples_set_to_ntriple(triples_nt_set)
    print(f"{prefix} triples_nt: {triples_nt[:100]}")  # Print the first 100 characters of the triples for debugging
    with open(path_to_save + f"/{prefix}_kg_{i}.nt", "w") as f:
        f.write(triples_nt) 
    
    # Use the URL from the sources column if available
    if url and url.strip():
        print(f"{prefix} url: {url}")
        quad_nt = extractor.convert_triples_set_to_nquads(triples_nt_set, url)
    else:
        print(f"No URL available for {prefix} {i}, using a default URL.")
        # Use a default URL if none is provided
        default_url = ""
        quad_nt = extractor.convert_triples_set_to_nquads(triples_nt_set, default_url)
        
    with open(path_to_save + f"/{prefix}_kg_{i}.nq", "w") as f:
        f.write(quad_nt) 

    imply_extractor = ExtractEntityImplies()
    entity_implications_list = imply_extractor.extract_entity_implies(entites_list)
    print(f"{prefix} entity_implications_list: {entity_implications_list}")
    with open(path_to_save + f"/{prefix}_entity_implications_{i}.json", "w") as f:
        f.write(json.dumps(entity_implications_list, indent=2))
    
    entity_implications_triples = set()
    for enity in entity_implications_list:
        implies = entity_implications_list[enity]
        for imp in implies:
            imp = imp.replace(" ", "_")
            enity = enity.replace(" ", "_")
            triple_ = (enity, "is_a", imp)
            entity_implications_triples.add(triple_)

    wikidata_entity_info = WikidataEntityExtention()
    for entity_ in entites_list:
        entity_wikiinfo_triples_2 = wikidata_entity_info.get_facts_about_entity(entity_, 10)
        if entity_wikiinfo_triples_2 is not None:
            entity_implications_triples.update(entity_wikiinfo_triples_2)
        
    triples_nt_set.update(entity_implications_triples)
    triples_nt = extractor.convert_triples_set_to_ntriple(triples_nt_set)
    with open(path_to_save + f"/{prefix}_prompt_extended_kg_{i}.nt", "w") as f:
        f.write(triples_nt)
    
    # Also create extended nquads file with the same URL
    if url and url.strip():
        print(f"{prefix} extended url: {url}")
        quad_nt_extended = extractor.convert_triples_set_to_nquads(triples_nt_set, url)
    else:
        print(f"No URL available for {prefix} extended {i}, using a default URL.")
        # Use a default URL if none is provided
        default_url = ""
        quad_nt_extended = extractor.convert_triples_set_to_nquads(triples_nt_set, default_url)
        
    with open(path_to_save + f"/{prefix}_prompt_extended_kg_{i}.nq", "w") as f:
        f.write(quad_nt_extended)
    
    return triples_nt, entites_list, entity_implications_list

def extract_and_save_claim(extractor, claim_dic, claim_dic_url, i, path_to_save):
    """
    Extract triples from a claim and save them to files.
    
    Parameters:
        extractor: The triple extractor object
        claim_dic: Dictionary of claims
        claim_dic_url: Dictionary of claim URLs
        i: The claim ID
        path_to_save: Path to save the output files
    """
    text_i = claim_dic[str(i)]
    url = claim_dic_url.get(str(i), None)
    return extract_and_save_claim_kg(extractor, text_i, "claim_prompt", i, path_to_save, url)

def extract_and_save_text(text_dic, prefix, i, path_to_save):
    """
    Save text to a file.
    
    Parameters:
        text_dic: Dictionary of texts
        prefix: The prefix for the output file (e.g., 'claim', 'explanation')
        i: The claim ID
        path_to_save: Path to save the output file
    """
    if str(i) not in text_dic or not text_dic[str(i)]:
        print(f"No {prefix} text for claim {i}, skipping text file creation.")
        return
        
    text_i = str(text_dic[str(i)])
    
    with open(path_to_save + f"/{prefix}_{i}.txt", "w") as f:
        f.write(text_i) 
    return

def extract_and_save_claim_text(claim_dic, i, path_to_save):
    """
    Save the claim text to a file.
    
    Parameters:
        claim_dic: Dictionary of claims
        i: The claim ID
        path_to_save: Path to save the output file
    """
    return extract_and_save_text(claim_dic, "claim", i, path_to_save)

def extract_and_save_explanation_text(explanation_dic, i, path_to_save):
    """
    Save the explanation text to a file.
    
    Parameters:
        explanation_dic: Dictionary of explanations
        i: The claim ID
        path_to_save: Path to save the output file
    """
    return extract_and_save_text(explanation_dic, "explanation", i, path_to_save)

def extract_and_save_main_text(main_text_dic, i, path_to_save):
    """
    Save the main text to a file.
    
    Parameters:
        main_text_dic: Dictionary of main texts
        i: The claim ID
        path_to_save: Path to save the output file
    """
    return extract_and_save_text(main_text_dic, "main_text", i, path_to_save)

def extract_and_save_expected_answer(answer_dic, i, path_to_save):
    """
    Save the expected answer (label) to a file.
    
    Parameters:
        answer_dic: Dictionary of answers
        i: The claim ID
        path_to_save: Path to save the output file
    """
    return extract_and_save_text(answer_dic, "expected_answer", i, path_to_save)

def run_extract_triple_from_pubhealth(input_path, output_path, index, logging=False, skip_kg_extraction=False, row_index = []):
    """
    Extract triples from PUBHEALTH dataset claims and save them to files.
    
    Parameters:
        input_path: Path to the input TSV file
        output_path: Path to save the output files
        index: List of claim IDs to process
        logging: Whether to enable logging
        skip_kg_extraction: Whether to skip the knowledge graph extraction step
    """
    # Check if the output directory exists
    if not os.path.exists(output_path):
        # Create the directory
        os.makedirs(output_path)
        if logging:
            print(f"Directory created: {output_path}")
    else:
        if logging:
            print(f"Directory already exists, and saving extracted triples into it: {output_path}")

    # Read the PUBHEALTH dataset
    claim_dic, claim_dic_url, answer_dic, explanation_dic, main_text_dic, claim_id_index = read_pubhealth_tsv_file(input_path)
    
    with open(output_path +'claim_id_index.json', 'w') as fp:
        json.dump(claim_id_index, fp)
    # Process each claim ID in the index
    counter = 0
    for i in row_index:
        prompt_num = i
        print("................................")
        print("Extracting  and row number, index_num : ", prompt_num , index[counter]  )
        counter +=1 
        print("from file name: ", input_path)
        print("Claim text: ", claim_dic[str(i)])
        print("................................")
        # Save the text files
        extract_and_save_claim_text(claim_dic, i, output_path)
        extract_and_save_explanation_text(explanation_dic, i, output_path)
        extract_and_save_main_text(main_text_dic, i, output_path)
        extract_and_save_expected_answer(answer_dic, i, output_path)
        
        # Extract triples from the texts and save them
        if not skip_kg_extraction:
            extractor = extract_triple()
            
            # Extract from claim
            try:
                triples_nt_claim, entites_list, entity_implications_list = extract_and_save_claim(extractor, claim_dic, claim_dic_url, i, output_path)
            except Exception as e:
                print(f"Error extracting knowledge graph for claim {i}: {e}")
                print("Skipping knowledge graph extraction for this claim.")

            # Extract from explanation
            try:
                if str(i) in explanation_dic and explanation_dic[str(i)]:
                    explanation_text = explanation_dic[str(i)]
                    extract_and_save_document_kg(extractor, explanation_text, "gold_evidence", i, output_path, claim_dic_url.get(str(i), None)) #explanation
            except Exception as e:
                print(f"Error extracting knowledge graph for explanation {i}: {e}")
                print("Skipping knowledge graph extraction for this explanation.")
            
            # Extract from main_text
            try:
                if str(i) in main_text_dic and main_text_dic[str(i)]:
                    main_text = main_text_dic[str(i)]
                    extract_and_save_document_kg(extractor, main_text, "evidence", i, output_path, claim_dic_url.get(str(i), None)) # main_text -> evidence to amek it compatible
            except Exception as e:
                print(f"Error extracting knowledge graph for main_text {i}: {e}")
                print("Skipping knowledge graph extraction for this main_text.")
            
            # Extract from label
            try:
                if str(i) in answer_dic and answer_dic[str(i)]:
                    label_text = answer_dic[str(i)]
                    extract_and_save_document_kg(extractor, label_text, "label", i, output_path, claim_dic_url.get(str(i), None))
            except Exception as e:
                print(f"Error extracting knowledge graph for label {i}: {e}")
                print("Skipping knowledge graph extraction for this label.")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Extract knowledge graphs from PUBHEALTH dataset")
    parser.add_argument("--input", default="", help="path to the input TSV file", type=str)
    parser.add_argument("--output_dir", default="", help="path to the output directory", type=str)
    parser.add_argument("--n", default=None, help="defines the from-to range of row indices to process, e.g., 0-10", type=str)
    parser.add_argument("--index", default=None, nargs="+", help="list of row indices in the tabular db to process, e.g., --index 0 1 2 3", type=int)
    parser.add_argument("--skip_kg", action="store_true", help="skip knowledge graph extraction (useful if LLM API is not available)")
    
    args = parser.parse_args()
    
    if args.input == "":
        args.input = "./llm_validator/data/PUBHEALTH/test.tsv"
    
    if args.output_dir == "":
        args.output_dir = "./llm_validator/data/PUBHEALTH/out_kg/"
    
    # Read the TSV file to get the claim_ids
    df = pd.read_csv(args.input, sep='\t')
    
    range_ = []
    if args.n:
        range_ = args.n.split("-")
    row_index = []
    
    print("range_: ", len(range_))

    if len(range_) > 1:
        row_start = int(range_[0])
        row_end = int(range_[1])
        print(f"Processing claims with row indices {row_start} to {row_end}.")
        
        # Get the actual claim_ids from the dataframe rows
        index = []
        row_index = []
        for i in range(row_start, row_end + 1):
            if i < len(df):
                index.append(str(df.iloc[i]['claim_id']))
                row_index.append(str(i))
        
        print(f"Claim IDs to process: {index}")
    elif args.index:
        try:
            row_index = [str(i) for i in args.index]
            index = []
            print(f"Processing claims with row indices: {row_index} and claim IDs: {index}")
            for i in row_index:
                if int(i) < len(df):
                    claim_id = str(df.iloc[int(i)]['claim_id'])
                    index.append(claim_id)
                    #row_index.append(str(i))
                    print(f"Row index {i} corresponds to claim ID {claim_id}")

                else:
                    print(f"Row index {i} is out of bounds for the dataset with {len(df)} rows.")
        except Exception as e:
            print(f"Error occurred while processing row index {i}: {e}")
    else:
        print("number of queries (claims) to process given by --n must be a positive number and be a range seprated by - , e.g., 0-10")
        exit(1)

    run_extract_triple_from_pubhealth(input_path=args.input, output_path=args.output_dir, index=index, skip_kg_extraction=args.skip_kg, row_index=row_index)
