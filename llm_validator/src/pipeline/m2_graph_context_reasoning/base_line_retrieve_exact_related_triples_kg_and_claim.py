#read files
import os
import json
from typing import List, Tuple
from egrag.egrag.llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller_azure_ import LLMCaller
import re
Triple = Tuple[str, str, str]

class retrieve_related_kg_triples:
    def __init__(self, path_to_save):
        self.path_to_save = path_to_save
        self.llm = LLMCaller( temperature=0)
        
   
    def get_matched_kg_triples(self, path_to_read, i):
        """
        Retrieves the matched triples from the specified path and index.
        
        Parameters:
            path_to_save (str): The path to the directory containing the matched triples.
            i (int): The index of the matched triples file to read.
            
        Returns:
            str: The content of the matched triples file.
        """
        list_a = ""
        list_b = ""
        path_to_read + "/claim_prompt_kg_"+ str(i) + ".nt",
        with open(path_to_read + "/claim_prompt_kg_"+ str(i) + ".nt", "r") as f:
            list_a = f.read()
            #print("set_a: ", set_a)
        with open(path_to_read + "/evidence_kg_"+ str(i) + ".nt", "r") as f:
            list_b = f.read()
            #print("set_b: ", set_b)
       
        triples_nt = self.related_triples(list_a, list_b)
        print("matched triples: ", triples_nt)
        with open(path_to_read + "/matched_triples"+ str(i) + ".nt", "w") as f:
            triples_str = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in triples_nt)
            f.write(triples_str)
        return triples_nt
    

    def parse_nt_string(self, nt_content: str) -> List[Triple]:
        """
        Parse a simple NT-like string (e.g., 'A B C .') into a list of triples.
        Assumes each line is: subject predicate object .
        """
        triples = []
        for line in nt_content.strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 4 or parts[-1] != '.':
                print(f"Skipping malformed line: {line}")
                continue
            subject = parts[0]
            predicate = parts[1]
            object_ = ' '.join(parts[2:-1])  # allow object to have spaces
            triples.append((subject, predicate, object_))
        return triples

    def related_triples(self,list_a, list_b ):

        triples1 = self.parse_nt_string(list_a)
        triples2 = self.parse_nt_string(list_b)

        # Extract heads and tails from both lists
        heads1 = set(head for head, _, _ in triples1)
        tails1 = set(tail for _, _, tail in triples1)
        
        heads2 = set(head for head, _, _ in triples2)
        tails2 = set(tail for _, _, tail in triples2)

        # Find common elements
        common_heads = heads1.intersection(heads2)
        common_tails = tails1.intersection(tails2)

           # Filter triples with common head/tail
        matched_triples = [triple for triple in triples2 if triple[0] in common_heads or triple[2] in common_tails]
        #matched_triples.extend(triples1)
        return  matched_triples # Return the matched triples

    
    def related_triples_by_llm(self, set_a, set_b):
        matching_triple_prompt =  """
    Task: Your task is to retrieve triples in second set that are related to entites in set one
    Rules: 
    1. Use mached entites between these sets. For matching use their names
    2.The matched triples must have a common entity or an entity connect to head or tail of triples in the first set

    Task description: the answer must include just those triples matched. Return nothing else than the triples in the output.
    Task Input: here first set of triples: """ + set_a + """ and second set: """ + set_b + """

        """

        #print("prompt: ", matching_triple_prompt)
        try:
            response = self.llm._call(matching_triple_prompt)#invoke
        except Exception as e:
            print("Error calling LLM: ", e)
            return "", []
        print("llm response", response)
        triples = response.split("\n")
        entites = []
        relations = []
        triples_nt = []
        for triple in triples:
            #print (triple, triple.split(" "))
            
            if triple.strip():  # Check if the line is not empty
                triple_raw = triple.split(" ")
                if len(triple_raw) < 3:
                    print("triple is too short: ", triple_raw)
                    continue
                
                print(triple_raw)
                head, relation, tail = triple_raw[0:3]
                tail =tail.split(".")[0] # remove the dot at the end
                triples_nt.append(f"{head} {relation} {tail} .")# Convert the triples to the .nt format
                entites.append(head)
                entites.append(tail)
                relations.append(relation)


path_to_read = "./data/AveriTec_2024_small_prototype/out_kg" 

if __name__ == "__main__":
    # Example usage
    path = './data/AveriTec_2024_small_prototype/train_selected_3000.json'
    path_to_save = "./data/AveriTec_2024_small_prototype/out_kg"  
    retriever = retrieve_related_kg_triples(path_to_save)
    for i in range(4):
        retriever.get_matched_kg_triples(path_to_read, i)


