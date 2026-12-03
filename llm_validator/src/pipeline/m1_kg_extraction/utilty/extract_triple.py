
import re

#from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller_azure_ import LLMCaller
from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller import LLMCaller

import os
#from dotenv import load_dotenv
import json
import unicodedata

# Test the setup 
class extract_triple:
    def __init__(self):
        # Load environment variables
        self.llm = LLMCaller() # temperature=0
        self.logging = False # set to False to disable logging


        self.prompt_correction = """
        Check given list triples and fix them, see if they are in the form of (subject, relation, object) triples (not less that 3 or more) and fix them using these rules:
        rule one: relations are having verbs, rule two: triples are only 3 parts, when they are more than 3 break them down to more triples, rule 3: connect triples broken down sentences by adding topic index number like: _1,_2,...
        for exmaple: 
        Chuck_Grassley, investigated , allegations_Democrats_colluded_with, Ukrainian_government
        becomes:
        Chuck_Grassley investigated allegations_topic_1
        allegations_topic_1 is_about Democrats_colluded_with_Ukrainian_government

        Another example:
        given:
        On_December_7_2023, special_counsel, indicted, Robert_Hunter_Biden_on, firearms-related_charges.
        
        detecting this is not a triple, making the 4 parts into two triples:
        special_counsel indicted_on_p1 On_December_7_2023 .
        special_counsel indicted_on_p1 Robert_Hunter_Biden .
        special_counsel indicted_on_p1 firearms-related_charges .
        by adding p1 to the predicte indicted_on we specified it to both Robert_Hunter_Biden and firearms-related_charges and therefore these two triples are.
        now do these conversions and for triples that are in correct shape just add them to the output. put each triple in a new line. return nothing else than the triples as the output. If no triples is given just return empty string.
        Now process these triples: 
        """


        self.prompt = """Do NER and use that to extract (subject, relation, object) triples where subject and objects are named entities and relation type, from this text below. Only output triples in form of 'subject relation object' connect words inside them by _ instead of space, return nothing else than the triples in the output. 
        In making entites keep the numerical explanations with numbers as one unite, for example  "USA budget costs  5.2$ million" becomes this triple: "USA_budget costs 5.2$_million ." 
        When a sentences is a series of connected fact, it does not fit in one triple, break it into several triples, but make them related by giving them an _id . 
        If an entity name is longer than one words, make connect them by _ . verbs are only in the relation part and subject and objects are entites (names). Add other triples in a new line and end each triple ends with a dot so it can be stored as a .nt file: \n \
Example: \n \
text = Hunter Biden had no experience in Ukraine or in the energy sector when he joined the board of Burisma. \n \
expected output: \n \
Hunter_Biden has_no_experience_in Ukraine. \n \
Hunter_Biden has_no_experience_in energy_sector. \n \
Hunter_Biden joined board_of_Burisma. \n \

When a long sentence is a series of connected fact, it does not fit in one triple, break it into two and use identifiers like: \n \
Example:\n \
FBI reported about countryX in 2024 that was 300 pages. \n \

FBI reported_about countryX  is not able to describe the facts of the sentence above. Instead, we generate a topic and index it as topic_i1:\n \
FBI reported FBI_report_topic_i1
FBI_report_topic_i1 is_about countryX 
FBI_report_topic_i1 is 300_pages 

Another example: \n \
sentence:
Chuck_Grassley investigated allegations that Democrats colluded with Ukrainian_government.
Always check genrated samples:
for this long sentences with two topics do a two step process:
initial break down:
Chuck_Grassley, investigated , allegations_Democrats_colluded_with, Ukrainian_government
correct conversion to triples (rule one: relations are having verbs, rule two: triples are only 3 parts, breaking down to more triples, rule 3: connect triples broken down sentences by adding topic index like: topic_2):
Chuck_Grassley investigated allegations_topic_2
allegations_topic_2 is_about Democrats_colluded_with_Ukrainian_government

Another example for long sentence: \n \
initial break down:
On_December_7_2023, special_counsel, indicted, Robert_Hunter_Biden_on, firearms-related_charges.
double check the output, detecting this is not a triple, making the 4 parts into two triples:
special_counsel indicted_on_p1 On_December_7_2023 .
special_counsel indicted_on_p1 Robert_Hunter_Biden .
special_counsel indicted_on_p1 firearms-related_charges .
by adding p1 to the predicte indicted_on we specified it to both Robert_Hunter_Biden and firearms-related_charges and therefore these two triples are

Another example: \n \
text = The text encoder is a Transformer with the architecture modifications. As a base size we use a 63M-parameter 12-layer 512-wide model with 8 attention heads. \n \
because it is "the encoder" we are talking about a specific encode, we assign an id to it 
Wrong output: \n \
Transformer is_a text_encoder.
Transformer has architecture_modifications. 
expected output: \n \
text_encoder_i1 is_a Transformer. \n \
text_encoder_i1 has architecture_modifications. \n \
text_encoder_i1 is_a base_size. \n \
text_encoder_i1 is_a 63M-parameter. \n \
text_encoder_i1 is_a 12-layer. \n \
text_encoder_i1 is_a 512-wide. \n \
text_encoder_i1 is_a model. \n \
text_encoder_i1 is_a 8_attention_heads. \n \

Another example of a wrongly generated triple: \n \
Tan_&_Le_2019 found allocating_additional_compute outperforms_allocating_to_one_dimension. \n \
expected output: \n \
Tan_&_Le_2019 found allocating_additional_compute_A allocating_additional_compute_A outperforms allocating_to_one_dimension. \n \
_A was added to the end of the first part of the relation to make it a unique concept key. So that it be used as a head again and not to be mixed by other entites. If there was one similar entity that was not the same I add _B to it to indicate their difference. \n \

Another second example of a wrongly generated triple: \n \
Tan_&_Le_2019 found_allocating_additional_compute. \n \
it was wrong because output is tuple not triple. expected output that seperates the verb 'found' in 'found_allocating_additional_compute' to become a relation: \n \
Tan_&_Le_2019 found allocating_additional_compute. \n \

Another example of a wrongly generated triple: \n \
Losm denied_using_influence.
it was wrong because output is tuple not triple. expected output that seperates the verb 'denied' in 'denied_using_influence' to become a relation, instead the triple must be: \n \
Losm denied using_influence. \n \

Another example of a wrongly generated triple (from text: Adam does not study English): \n \
Adam study English.
it was wrong because output is positive but the verb is "does_not_study, the correct triple extracted from this text is:\n \
Adam does_not_study English. \n \

Another example of a wrongly generated triple (from text: Adam does not study English): \n \
Adam does_not_study_English. \n \
it was wrong because output is tuple and not a triple. To solve it we break the verb part(does_not_study) into a relation:\n \
Adam does_not_study English. \n \

Another example to recognize one topic is not specific enough so we use another sentence near to it generate correct triple (from text: Adam does not study English. Adam Sandlers is American): \n \
Adam_Sandlers  does_not_study English .
Adam_Sandlers is American .
(here the Adam in the first sentence was not unique, we used the following sentence find extra information(family name) to make it unique.) 
Do not give any error message, If a sentence is incomplete or input is empty just ignore that, return empty for that.
 
Now do the same for this text below: \n \
"""

    def formatString(self, value, allow_unicode=False):
        value = str(value)
        if allow_unicode:
            value = unicodedata.normalize('NFKC', value)
        else:
            value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
        return(value)


    def extract_and_return_entites_and_triples(self, text):
        # This function is used to extract entities and triples from the text using the LLM
        # It uses the LLMCaller class to call the LLM and get the response
        # The response is then processed to extract entities and triples
        # The function returns a list of entities and a list of triples
            
        # among tested Mixtral-8x7B-Instruct-v0.1-GPTQ mixed up what it was supposed to do so far gpt-4o was best.
        text = self.formatString(text, allow_unicode=False )
        if text == "":
            print("Warning: empty text input for triple extraction, returning empty output")
            return set(),[],[]
        #print("Extracting triples for reformatted text[0:30]: ", text[0:30])
        if self.logging:
            print("Extracting triples for reformatted text: ", text, flush=True)
        try:
            response = self.llm._call(self.prompt + text)#invoke 
            print("LLM response for triple extraction: ", response, flush=True)
            
            if response == "" or response == '""':
                print("LLM returned empty response for triple extraction, returning empty output")
                #return set(),[],[]
                exit(0)
        except Exception as e:

            print("Error calling LLM in extract_triple.py file function extract_and_return_entites_and_triples(), error is: ", str(e), flush=True)
            print("text that caused the error: ", text, flush=True)
            #print("the promot used:" , self.prompt, flush=True)
            #return "", []
            import time
            for i in range(0,5):
                print(f"In triple extraction: trying number {i} to call the llm again after 1 minute",flush=True)
                time.sleep(160)
                try:
                    response = self.llm._call(self.prompt_correction + response)#invoke
                    break
                except Exception as e:
                    if i > 5:
                        #raise ("tried 30 times in 60 mins and the llm was not responsive.")
                        print ("tried 5 times in 5 mins and the llm was not responsive.")
                        return  set(),[],[]
                    else:
                        continue
            
        if self.logging:
            print("initial llm response", response , flush=True)
            print("now corrected:", flush=True)
        try:
            response = self.llm._call(self.prompt_correction + response)#invoke
        except Exception as e:
            print("Error calling LLM in extract_triple.py file, second time trying, in extract_and_return_entites_and_triples() error is: ", str(e), flush=True)
            print("text that caused the error: ", text, flush=True)
            print("initial llm response applied to text", response , flush=True)
            #print("the promot used:" , self.prompt, flush=True)
            import time
            for i in range(0,5):
                print(f"In prompt_correction: trying number {i} to call the llm again after 1 minute", flush=True)
                time.sleep(160)
                try:
                    response = self.llm._call(self.prompt_correction + response)#invoke
                    break
                except Exception as e:
                    if i > 5:
                        print("Error calling LLM in extract_triple.py file, error is: ", str(e), flush=True)
                        print ("tried 30 times in 60 mins and the llm was not responsive. Giving up", flush=True)
                        #raise ("tried 30 times in 60 mins and the llm was not responsive.")
                        return  set(),[],[]
                    else:
                        continue
                

        if self.logging:
            print("llm response", response, flush=True)

        triples = response.split("\n")
        entites = []
        relations = []
        triples_nt = []
        triple_set = set()
        for triple in triples:
            if self.logging:
                print (triple, triple.split(" "))
            
            if triple.strip():  # Check if the line is not empty
                triple_raw = triple.split(" ")
                if len(triple_raw) < 3:
                    print("triple is too short: ", triple_raw)
                    continue
                
                print(triple_raw)
                head, relation, tail = triple_raw[0:3]
                
                try:
                    if tail[len(tail)-1] == ".":
                        tail = tail[0:len(tail)-1]
                except:
                    print("tail probably has zero lenght, ignoring the triple")
                    continue
                
                #tail =tail.split(".")[0] # remove the dot at the end
                triple_set.add((head, relation, tail))
                #triples_nt.append(f"{head} {relation} {tail} .")# Convert the triples to the .nt format
                entites.append(head)
                entites.append(tail)
                relations.append(relation)
        # Remove duplicates
        entites = list(set(entites))
        relations = list(set(relations))
        
        if self.logging:
            print("entities: ", entites)
            print("relations: ", relations)
        
        #triples_nt = "\n".join(triples_nt)
        return triple_set, entites, relations   #triples_nt
    
    def convert_triples_set_to_ntriple(self, triple_set):
        triples_nt = []
        for index, triple_raw in enumerate(triple_set):
            head, relation, tail = triple_raw[0:3]
            triples_nt.append(f"{head} {relation} {tail} .")# Convert the triples to the .nt format
        triples_nt = "\n".join(triples_nt)
        return triples_nt # string

    def convert_triples_set_to_nquads(self, triple_set, url):
        triples_nt = []
        for index, triple_raw in enumerate(triple_set):
            head, relation, tail = triple_raw[0:3]
            triples_nt.append(f"{head} {relation} {tail} <{url}> .")# Convert the triples to the .nt format
        triples_nt = "\n".join(triples_nt)
        return triples_nt # string

    def extract_and_return_dbpedia_matches(self,entites_list):
        entity_matches = dict()
        for i, entity in enumerate(entites_list):#find entity matching in dpedia
            #prompt = "For the entity "+entity+", list some related entities from DBpedia"
            #response = llm.invoke(prompt)
            #print("response: related entites ", response)
            prompt = "For the entity: '"+ entity +"', return url of a best matching entity from DBpedia. Do not explain, just give the requested URIs. If you do not find a match just return empty string."
            response = self.llm._call(prompt) #invoke
            if response != "" and response != '""':
                entity_matches[entity] = response
            #related_entities = response.split("\n")
            #for related_entity in related_entities:
            #    if related_entity.strip():  # Check if the line is not empty
            #        entites.append(head)
        print("Entity matches found in dbpedia: ", entity_matches)
        return entity_matches  
          

