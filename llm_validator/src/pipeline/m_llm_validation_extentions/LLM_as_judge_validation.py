import os
# ...
env = dict(os.environ)
# safer caps (do these even if you avoid KMP_DUPLICATE_LIB_OK)
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
#calls LLM and answers the claim question using provided data 

from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller import LLMCaller
import os
from dotenv import load_dotenv
import json

class LLMasJudgeValidation:
    
    def __init__(self):
        # Load environment variables
        self.llm = LLMCaller()

        
    def call_llm(self, query):
        return self.llm._call(query)

            
    def call_llm_as_graph_rag(self, claim, evidence):
            
        self.prompt = """answer the claim question using the provided data.
        claim: """+ claim+ """
        evidence: """+ evidence + """
        only answer the question as Yes or No, or 'I am not sure.' do not explain.
        """
        print(self.prompt)
        self.prompt2=  """answer the claim question as Yes or No or 'I am not sure.', do not explain.
        claim: """+ claim +"""
        """
        
        try:
            response2 = self.llm._call(self.prompt2)#invoke
        except Exception as e:
            print("Error calling LLM: ", e)
            return "", []
        print("LLM response with out context:", response2)
        


        try:
            response = self.llm._call(self.prompt)#invoke
        except Exception as e:
            print("Error calling LLM: ", e)
            return "", []
        print("LLM response with context:", response)

        return response



    def read_claim_and_machted_evidence_kg(self, index, path_to_read_answer_claim_dic, path_to_read_matched_triples):
        """
        Reads the claim and matched evidence from the specified path.
        
        Parameters:
            path_to_read (str): The path to the directory containing the claim and matched evidence.
            i (int): The index of the matched triples file to read.
            
        Returns:
            str: The content of the matched triples file.
        """

        with open(path_to_read_answer_claim_dic + "/claim_dic.txt", "r") as f:
            claim_dict =  json.load(f)

            print("claim_dict item of ",str(index), ":", claim_dict[str(index)])
        with open(path_to_read_matched_triples + "/matched_triples"+str(index)+".nt", "r") as f:
            context = f.read()
            print("context: ", context)
        return claim_dict[str(index)], "".join(context)
        

    
    # call_llm_with_kg_context
    def llm_rag(self, query, kg_context):
        """
        call_llm_with_kg_context
        """

        prompt = f"""use knowledge graph context below and answer this question, or claim
        
        ### here is the KG context:
        {kg_context}

        and here is the claim or query:
        {query}
        Now give your answer to that question:
        """
        return self.call_llm(prompt)
        
    def vanilla_llm(self, query):
        """
        call_llm_out_kg_context
        """
        return self.call_llm(query)
        

    def llm_as_judge(self, query, kg_context):
        vanilla_llm_output = self.vanilla_llm(query)
        prompt = f"""use knowledge graph context below and evaluate the output of 
        an llm if is correct or not.  out put be in shape of : Right, Wrong and correct answer
        
        ### here is the LLM output to evaluate: 
        {vanilla_llm_output}

        ### here is the KG context:
        {kg_context}

        Now give your judgement in Right Wrong and correct answer:
        """
        return self.call_llm(prompt)


        
    def run_example_experiment_llm_as_judge(self, index, path_to_read_dic, path_to_read_kg):
        
        claim, evidence = self.read_claim_and_machted_evidence_kg(index, path_to_read_dic, path_to_read_kg)
        self.call_llm_as_graph_rag(claim, evidence)

        return 
        
        
        
# for testing:
if __name__ == "__main__":
    validator = LLMasJudgeValidation()
    path_to_read_dic = "llm_validator/data/AveriTec_selected12000/p1_dic"
    path_to_read_kg = "llm_validator/data/AveriTec_selected12000/1_out_kg"
    index = 0
    validator.run_example_experiment_llm_as_judge(index=index, path_to_read_dic=path_to_read_dic, path_to_read_kg=path_to_read_kg)
