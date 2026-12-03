#from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller_azure_ import LLMCaller
from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller import LLMCaller

class ExtractEntityImplies():
    

    def __init__(self):
        # Load environment variables
        self.llm =  LLMCaller()
        self.logging = False
        self.prompt_claim_entity_implies = """ 
            List 10 distinctive properties of the entity I give you, each in one and up to three words. 
            Include the relationship type (e.g., 'country_of', 'person_') for each property. Ensure that these properties are unique, specific,
            and descriptive enough to clearly imply the identity of the entity without mentioning the name, even without additional context.
            Each property must be self-sufficient and representative of the entity without relying on other items for clarity.
            Avoid using actions or roles as properties; instead, frame properties to reflect the entity's organizational nature or function.
            If applicable, ensure that the type of entity, such as 'country', is included in the property for clarity. Provide the response as a comma-separated list: 
        """
    def extract_entity_implies(self, enity_list):
        # among tested Mixtral-8x7B-Instruct-v0.1-GPTQ mixed up what it was supposed to do so far gpt-4o was best.
        if self.logging:
            print("entity_list: ", enity_list)
        
        implications_list = {}
        triples_list = ""
        print("Extracting implications for entities in extract_entity_implies.py file using llm, here is the list of entites : ", enity_list)
        for entity_ in enity_list:
            try:
                response = self.llm._call(self.prompt_claim_entity_implies + entity_)#invoke
                if response != "" and response != '""':
                    implications_list[entity_] = response.split(",")
            except Exception as e:
                print("Error calling LLM in extract_entity_implies.py file, error is: ", e)
                print("entity that caused the error: ", entity_)
                print("prompt used: ", self.prompt_claim_entity_implies + entity_)
                return "", []
            if self.logging:
                print("llm response", response)
        return implications_list