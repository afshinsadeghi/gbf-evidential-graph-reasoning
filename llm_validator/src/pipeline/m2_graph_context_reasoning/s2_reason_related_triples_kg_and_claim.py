#read files
import os
import json
import logging
import sys
import csv
import time
from typing import List, Tuple

# Add current directory to Python path for qwen_vector_sim import
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

import re
# Use relative import for qwen_faiss_rag
#from qwen_faiss_rag import QwenFaissRAG
Triple = Tuple[str, str, str]
import networkx as nx
from steinernet import SteinerNet
from qwen_vector_sim import VectorSim

# Set up logging
logging_level = os.environ.get('DEBUG_LEVEL', 'INFO')
numeric_level = getattr(logging, logging_level, logging.INFO)
logging.basicConfig(level=numeric_level, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class retrieve_related_kg_triples:
    def __init__(self, embedd_threshold: float = 0.72):
        """
        Initializes the retrieve_related_kg_triples class.
        This class is used to retrieve related triples from knowledge graphs based on matched entities.

        :param embedd_threshold: Qwen cosine-similarity threshold used for
            entity/relation matching in text_embedd mode. Default 0.72
            reproduces the original paper setting. Lower values (e.g. 0.65
            or 0.60) broaden matching — useful when gold-mode retrieval
            recall is low (many claims produce no matched_triples).
        """
        # Add the parent directory to the Python path to find LLMCaller
        import sys
        import os
        parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sys.path.append(parent_dir)
        self.llm = None
        self.embedd_threshold = float(embedd_threshold)
        self.embedd_sim = VectorSim(
            model_name="Qwen/Qwen3-Embedding-4B",   # Qwen3-Embedding-4B  #-0.6B
            default_threshold=self.embedd_threshold,
        )
        logger.info(f"Initialized retrieve_related_kg_triples "
                    f"(Qwen embedd_threshold={self.embedd_threshold})")

   
    def get_save_matched_kg_triples(self, type, path_to_read, path_to_save, i):
        """
        Retrieves the matched triples from the specified path and index.
        
        Parameters:
            path_to_read
            path_to_save (str): The path to the directory containing the matched triples.
            i (int): The index of the matched triples file to read.
            
        Returns:
            str: The content of the matched triples file.
        """
        # Make paths absolute but don't add "../../../.." which causes issues
        path_to_read = os.path.abspath(path_to_read)
        path_to_save = os.path.abspath(path_to_save)
        
        logger.info(f"Reading files from: {path_to_read}")
        logger.info(f"Saving files to: {path_to_save}")
        logger.info(f"Processing index: {i}")
        logger.info(f"Using method: {type}")
        
        # List all files in the directory to help with debugging
        try:
            files_in_dir = os.listdir(path_to_read)
            logger.debug(f"Files in {path_to_read}: {files_in_dir}")
        except Exception as e:
            logger.error(f"Error listing files in {path_to_read}: {e}")
        
        # Check if the root directory has the files
        try:
            root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path_to_read))))
            files_in_root = os.listdir(root_dir)
            logger.debug(f"Files in root directory {root_dir}: {files_in_root}")
        except Exception as e:
            logger.error(f"Error listing files in root directory: {e}")
            
        # Check if claim_verifier_lib has the files
        try:
            claim_verifier_lib_dir = os.path.join(root_dir, "claim_verifier_lib")
            if os.path.exists(claim_verifier_lib_dir):
                files_in_claim_verifier_lib = os.listdir(claim_verifier_lib_dir)
                logger.debug(f"Files in claim_verifier_lib: {files_in_claim_verifier_lib}")
        except Exception as e:
            logger.error(f"Error listing files in claim_verifier_lib: {e}")

        list_a = ""    # claim 
        list_b = ""    # evidence 
        list_claim_extended = ""
        list_c = ""   # gold evidence
        list_b_q = "" # evidence nq 
        list_c_q = "" # gold evidence nq
        list_d = ""   # answer
        list_d_q = "" # answer q
        implications = {}  # implications
        
        # Try to read claim_prompt_kg_{i}.nt
        file_path = os.path.join(path_to_read, f"claim_prompt_kg_{i}.nt")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_a = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Try to find the file in the root directory
            root_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path_to_read)))), f"claim_prompt_kg_{i}.nt")
            logger.info(f"Trying to read from root: {root_file_path}")
            try:
                with open(root_file_path, "r") as f:
                    list_a = f.read()
                    logger.info(f"Successfully read from root: {root_file_path}")
            except FileNotFoundError:
                logger.warning(f"File not found in root directory: {root_file_path}")
                print(f"Topic {i} Returning from finding related topic because did not find claim file:" , file_path)
                return
                # Continue with empty string instead of returning
        
        # Try to read claim_prompt_extended_kg_{i}.nt
        file_path = os.path.join(path_to_read, f"claim_prompt_extended_kg_{i}.nt")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_claim_extended = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Continue with empty string instead of returning
        
        # Try to read evidence_kg_{i}.nt
        file_path = os.path.join(path_to_read, f"evidence_kg_{i}.nt")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_b = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Try with topic in the name
            topic_file_path = os.path.join(path_to_read, f"evidence_kg_topic{i}.nt")
            logger.info(f"Trying to read with topic in name: {topic_file_path}")
            try:
                with open(topic_file_path, "r") as f:
                    list_b = f.read()
                    logger.info(f"Successfully read: {topic_file_path}")
            except FileNotFoundError:
                logger.warning(f"File not found: {topic_file_path}")
                # Try to find evidence_0.nt in claim_verifier_lib
                claim_verifier_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path_to_read)))), "claim_verifier_lib", f"evidence_{i}.nt")
                logger.info(f"Trying to read from claim_verifier_lib: {claim_verifier_file_path}")
                try:
                    with open(claim_verifier_file_path, "r") as f:
                        list_b = f.read()
                        logger.info(f"Successfully read from claim_verifier_lib: {claim_verifier_file_path}")
                except FileNotFoundError:
                    logger.warning(f"File not found in claim_verifier_lib: {claim_verifier_file_path}")
                    # Continue with empty string instead of returning
        
        # Try to read gold_evidence_kg_{i}.nt
        file_path = os.path.join(path_to_read, f"gold_evidence_kg_{i}.nt")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_c = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Try with topic in the name
            topic_file_path = os.path.join(path_to_read, f"gold_evidence_kg_topic{i}.nt")
            logger.info(f"Trying to read with topic in name: {topic_file_path}")
            try:
                with open(topic_file_path, "r") as f:
                    list_c = f.read()
                    logger.info(f"Successfully read: {topic_file_path}")
            except FileNotFoundError:
                logger.warning(f"File not found: {topic_file_path}")
                # Continue with empty string instead of returning
        
        # Try to read evidence_kg_{i}.nq
        file_path = os.path.join(path_to_read, f"evidence_kg_{i}.nq")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_b_q = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Try with topic in the name
            topic_file_path = os.path.join(path_to_read, f"evidence_kg_topic{i}.nq")
            logger.info(f"Trying to read with topic in name: {topic_file_path}")
            try:
                with open(topic_file_path, "r") as f:
                    list_b_q = f.read()
                    logger.info(f"Successfully read: {topic_file_path}")
            except FileNotFoundError:
                logger.warning(f"File not found: {topic_file_path}")
                # Continue with empty string instead of returning
        
        # Try to read gold_evidence_kg_{i}.nq
        file_path = os.path.join(path_to_read, f"gold_evidence_kg_{i}.nq")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_c_q = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Try with topic in the name
            topic_file_path = os.path.join(path_to_read, f"gold_evidence_kg_topic{i}.nq")
            logger.info(f"Trying to read with topic in name: {topic_file_path}")
            try:
                with open(topic_file_path, "r") as f:
                    list_c_q = f.read()
                    logger.info(f"Successfully read: {topic_file_path}")
            except FileNotFoundError:
                logger.warning(f"File not found: {topic_file_path}")
                # Continue with empty string instead of returning
        
        # Try to read answer_prompt_kg_{i}.nt
        file_path = os.path.join(path_to_read, f"answer_prompt_kg_{i}.nt")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_d = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Continue with empty string instead of returning

        # Try to read answer_prompt_kg_{i}.nq
        file_path = os.path.join(path_to_read, f"answer_prompt_kg_{i}.nq")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r") as f:
                list_d_q = f.read()
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Continue with empty string instead of returning
        
        # Try to read claim_entity_implications_{i}.json
        file_path = os.path.join(path_to_read, f"claim_entity_implications_{i}.json")
        logger.info(f"Trying to read: {file_path}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                implications = json.load(f)
                logger.info(f"Successfully read: {file_path}")
        except FileNotFoundError:
            logger.warning(f"File not found: {file_path}")
            # Continue with empty dictionary instead of returning
        
        # Check if we have enough data to proceed
        if not list_a and not list_b:
            logger.error("No claim or evidence data found. Cannot proceed.")
            return []
        
        # Log what we found
        logger.info(f"Found claim data: {bool(list_a)}")
        logger.info(f"Found extended claim data: {bool(list_claim_extended)}")
        logger.info(f"Found evidence data: {bool(list_b)}")
        logger.info(f"Found gold evidence data: {bool(list_c)}")
        logger.info(f"Found evidence nq data: {bool(list_b_q)}")
        logger.info(f"Found gold evidence nq data: {bool(list_c_q)}")
        logger.info(f"Found answer data: {bool(list_d)}")
        logger.info(f"Found implications data: {bool(implications)}")
     
        logger.info("Parsing triples from files")
        triples1, entity_set_calim = self.parse_nt_string(list_a)
        logger.debug(f"Parsed {len(triples1)} triples from claim data")
        
        triples1_extended, entity_set_calim_ext = self.parse_nt_string(list_claim_extended)
        logger.debug(f"Parsed {len(triples1_extended)} triples from extended claim data")
        
        triples2, entity_set_evidence = self.parse_nt_string(list_b)
        logger.debug(f"Parsed {len(triples2)} triples from evidence data")
        
        triples_gold, entity_set_evidence_gold = self.parse_nt_string(list_c)
        logger.debug(f"Parsed {len(triples_gold)} triples from gold evidence data")
        
        triples_answer, entity_set_answer = self.parse_nt_string(list_d)
        logger.debug(f"Parsed {len(triples_answer)} triples from answer data")

        triples2_, triples2_url_dic_ , entity_set_evidence = self.parse_nq_string(list_b_q)
        logger.debug(f"Parsed {len(triples2)} triples from evidence nq data")
        
        triples_gold_, triples_gold_url_dic_, entity_set_evidence_gold = self.parse_nq_string(list_c_q)
        logger.debug(f"Parsed {len(triples_gold)} triples from gold evidence nq data")

        triples_answer_, triples_answer_url_dic_, entity_set_evidence_gold = self.parse_nq_string(list_d_q)
        logger.debug(f"Parsed {len(triples_answer_)} triples from answer nq data")
        

        matched_triples = []
        matched_triples_gold = []
        matched_triples_answer = []
        matched_triples_extended = []
        matched_triples_gold_extended = []
        matched_triples_answer_extended = []

        matched_entities = []
        matched_entities_gold = []
        matched_entities_answer = []
        matched_entities_extended = []
        matched_entities_gold_extended = []
        matched_entities_answer_extended = []

        if list_b_q == "" and list_c_q == "" and list_d_q == "": # evidence, gold, answer
            print(f"Topic {i} Returning because none of evidence, gold, answer files are present or having proper data inside.")
            return

        if len(triples1) == 0:
            logger.error("No triples parsed from claim data. Cannot proceed.")
            return [], [],[],[],[],[]
        if type == "exact":
            if len(triples2) > 0:
                matched_triples = self.get_related_triples_by_exact_match_entities(triples1, triples2, implications)
                matched_triples_extended = self.get_related_triples_by_exact_match_entities(triples1_extended, triples2, implications)
            if len(triples_gold) > 0:
                matched_triples_gold = self.get_related_triples_by_exact_match_entities(triples1, triples_gold, implications)
                matched_triples_gold_extended = self.get_related_triples_by_exact_match_entities(triples1_extended, triples_gold, implications)
            if len(triples_answer) > 0:
                matched_triples_answer = self.get_related_triples_by_exact_match_entities(triples1, triples_answer, implications)
                matched_triples_answer_extended = self.get_related_triples_by_exact_match_entities(triples1_extended, triples_answer, implications)

        elif type == "text_embedd":
            if len(triples2) > 0:
                matched_triples, matched_entities = self.get_related_triples_by_text_embedd_match_entities(triples1, triples2, implications)
                matched_triples_extended, matched_entities_extended = self.get_related_triples_by_text_embedd_match_entities(triples1_extended, triples2, implications)

            if len(triples_gold) > 0:
                matched_triples_gold, matched_entities_gold = self.get_related_triples_by_text_embedd_match_entities(triples1, triples_gold, implications)
                matched_triples_gold_extended, matched_entities_gold_extended = self.get_related_triples_by_text_embedd_match_entities(triples1_extended, triples_gold, implications)

            if len(triples_answer) > 0:
                matched_triples_answer , matched_entities_answer = self.get_related_triples_by_text_embedd_match_entities(triples1, triples_answer, implications)
                matched_triples_answer_extended, matched_entities_answer_extended = self.get_related_triples_by_text_embedd_match_entities(triples1_extended, triples_answer, implications)

        elif type == "llm":
            if len(triples2) > 0:
                matched_triples = self.get_related_triples_by_llm(triples1, triples2, implications)
                matched_triples_extended = self.get_related_triples_by_llm(triples1_extended, triples2, implications)
            if len(triples_gold) > 0:
                matched_triples_gold = self.get_related_triples_by_llm(triples1, triples_gold, implications)
                matched_triples_gold_extended = self.get_related_triples_by_llm(triples1_extended, triples_gold, implications)
            if len(triples_answer) > 0:
                matched_triples_answer = self.get_related_triples_by_llm(triples1, triples_answer, implications)
                matched_triples_answer_extended = self.get_related_triples_by_llm(triples1_extended, triples_answer, implications)
        else:
            raise ValueError("Unknown type: " + type)
        if not matched_triples or len(matched_triples) == 0:
            print(f"No matched triples for topic {i} in evidence found.")
            matched_triples = []
        if not matched_triples_gold or len(matched_triples_gold) == 0:
            print(f"No matched triples for topic {i} in gold evidence found.")
            matched_triples_gold = []
        if not matched_triples_answer or len(matched_triples_answer) == 0:
            print(f"No matched triples for topic {i} in answer evidence found.")
            matched_triples_answer = [] 
        print(f"matched triples count for topic {i}: {len(matched_triples)}")
        #print(matched_triples)
        print(f"matched triples gold count for topic {i}: {len(matched_triples_gold)} ")
        #print(matched_triples_gold)
        print(f"matched triples answer count for topic {i}: {len(matched_triples_answer)} ")
        print(matched_triples_answer)

        matched_triples_extend_by_one_hop =  self.extended_by_one_hop(matched_triples, triples2)
        matched_triples_gold_extend_by_one_hop =  self.extended_by_one_hop(matched_triples_gold, triples_gold)
        #matched_triples_answer_extend_by_one_hop =  self.extended_by_one_hop(matched_triples_answer, triples_answer)

        matched_triples_of_extended_claim_extend_by_one_hop =  self.extended_by_one_hop(matched_triples_extended, triples2)
        matched_triples_of_extended_claim_gold_extend_by_one_hop =  self.extended_by_one_hop(matched_triples_gold_extended, triples_gold)
        #matched_triples_of_extended_claim_answer_extend_by_one_hop =  self.extended_by_one_hop(matched_triples_answer_extended, triples_answer)

        # CSV log file path (same directory as path_to_save)
        steiner_log_path = os.path.join(path_to_save, "steiner_run_log.csv")
        steiner_log_header = [
            "topic_index", "run_label",
            "entities_before", "entities_after",
            "triples_before", "triples_after",
            "elapsed_sec"
        ]
        steiner_log_file_exists = os.path.isfile(steiner_log_path)

        def _steiner_timed_log(label, init_triples, extended_triples, entities, entities_before_count):
            """Run steiner_tree_clustering, measure time, log to CSV, return result."""
            t0 = time.time()
            result = self.steiner_tree_clustering(init_triples, extended_triples, entities)
            elapsed = time.time() - t0
            entities_after_count = len(entities) if entities is not None else 0
            row = {
                "topic_index": i,
                "run_label": label,
                "entities_before": entities_before_count,
                "entities_after": entities_after_count,
                "triples_before": len(init_triples),
                "triples_after": len(result),
                "elapsed_sec": round(elapsed, 4),
            }
            write_header = not os.path.isfile(steiner_log_path)
            with open(steiner_log_path, "a", newline="", encoding="utf-8") as csvf:
                writer = csv.DictWriter(csvf, fieldnames=steiner_log_header)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            return result

        # terminals-> matched triples, graph ->matched triples plus one hop
        print("terminals-> matched triples, graph ->matched triples plus one hop")
        # matched triples for evidence with claim as graph
        print("Before Steiner tree clustering, matched triples count: ", len(matched_triples))

        print(len(matched_entities),  "matched entities count before steiner tree clustering")
        matched_triples = _steiner_timed_log(
            "evidence_claim", matched_triples, matched_triples_extend_by_one_hop, matched_entities, len(matched_entities))
        print(len(matched_entities),  "matched entities count after steiner tree clustering")


        print("after Steiner tree clustering, matched triples count: ", len(matched_triples))
        # repeat for gold, matched triples for gold triples with claim as graph:
        print("Before Steiner tree clustering for gold, matched triples count: ", len(matched_triples_gold)  )
        matched_triples_gold = _steiner_timed_log(
            "gold_claim", matched_triples_gold, matched_triples_gold_extend_by_one_hop, matched_entities_gold, len(matched_entities_gold))
        print("after Steiner tree clustering, matched triples count: ", len(matched_triples_gold))
        # repeat for answer, matched triples for answer triples with claim as graph:
        #print("Before Steiner tree clustering for answer, matched triples count: ", len(matched_triples_answer)  )
        #matched_triples_answer = self.steiner_tree_clustering( matched_triples_answer, matched_triples_answer_extend_by_one_hop, matched_entities_answer)
        #print("after Steiner tree clustering, matched triples count: ", len(matched_triples_answer))
        
        print("")
        # terminals-> matched triples, based graph ->extended claim matched, plus one hop
        print("terminals-> matched triples, based graph ->extended claim matched, plus one hop")
        # matched triples for evidence with extended claim as graph
        print("Before Steiner tree clustering, matched triples count: ", len(matched_triples_extended)  )
        matched_triples_extended = _steiner_timed_log(
            "evidence_extended_claim", matched_triples_extended, matched_triples_of_extended_claim_extend_by_one_hop, matched_entities_extended, len(matched_entities_extended))
        print("after Steiner tree clustering, matched triples count: ", len(matched_triples_extended))
        # compare what entities are removed in the steiner tree clustering
        
        #for triple_ in matched_triples_of_extended_claim_extend_by_one_hop:
        #    if triple_ not in matched_triples_extended:
        #        print("removed triple in steiner tree clustering: ", triple_)
        print("list of claim entities: ", triples1) 
        terminal_entities = set()
        for triple in triples1:
            terminal_entities.add(triple[0])
            terminal_entities.add(triple[2])
        print("now for prunning:")
        print("terminal entities gained on triples1: ", terminal_entities)
        # print("matched entities extended: ", matched_entities_extended)
        pruned_ = self.prune_graph_nodes_from_a_distance( matched_triples_extended, cut_range=2,terminal_entities=matched_entities_extended)
        print("after pruning nodes from a distance of 2, matched triples count: ", len(pruned_))

        # repeat for gold, gold triples with extended claim as graph
        print("Before Steiner tree clustering for gold, matched triples count: ", len(matched_triples_gold)  )
        matched_triples_gold_extended = _steiner_timed_log(
            "gold_extended_claim", matched_triples_gold_extended, matched_triples_of_extended_claim_gold_extend_by_one_hop, matched_entities_gold_extended, len(matched_entities_gold_extended))
        print("after Steiner tree clustering, matched triples count: ", len(matched_triples_gold_extended))

        # repeat for answer
        #print("Before Steiner tree clustering for answer, matched triples count: ", len(matched_triples_answer)  )
        #matched_triples_answer_extended = self.steiner_tree_clustering( matched_triples_answer_extended, matched_triples_of_extended_claim_answer_extend_by_one_hop, matched_entities_answer_extended)
        #print("after Steiner tree clustering, matched triples count: ", len(matched_triples_answer_extended))

        # now use  matched_triples_ matched_triples_gold_ matched_triples_answer_

        #todo compare what entities are removed in the steiner tree clustering

        # compare seoncd set of matched triples with first set , what entites are added and if they are helpful


        # Save the results
        # Ensure the output directory exists before writing
        os.makedirs(path_to_save, exist_ok=True)

        # save the pruned_ as well
        with open(os.path.join(path_to_save, f"pruned_matched_triples{i}_"+type+".nt"), "w") as f:
                triples_str = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in pruned_)
                f.write(triples_str)
        with open(os.path.join(path_to_save, f"pruned_matched_triples{i}_"+type+".nq"), "w") as f:
            triples_str = ""
            for triple in pruned_:
                url = ""
                if triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"  
            f.write(triples_str) 


        with open(os.path.join(path_to_save, f"matched_triples{i}_"+type+".nt"), "w") as f:
                triples_str = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples)
                f.write(triples_str)
        with open(os.path.join(path_to_save, f"matched_triples{i}_"+type+".nq"), "w") as f:
            triples_str = ""
            for triple in matched_triples:
                url = ""
                if triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"  
            f.write(triples_str)
        
        with open(os.path.join(path_to_save, f"matched_triples_gold{i}_"+type+".nt"), "w") as f:
                triples_str_gold= '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples_gold)
                f.write(triples_str_gold)
        with open(os.path.join(path_to_save, f"matched_triples_gold{i}_"+type+".nq"), "w") as f:
            triples_str_gold = ""
            for triple in matched_triples_gold:
                url = ""
                if triples_gold_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples_gold_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str_gold += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"              
            f.write(triples_str_gold)
        
        with open(os.path.join(path_to_save, f"matched_triples_extended{i}_"+type+".nt"), "w") as f:
            triples_str_extended = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples_extended)
            f.write(triples_str_extended)
        with open(os.path.join(path_to_save, f"matched_triples_extended{i}_"+type+".nq"), "w") as f:
            triples_str_extended = ""
            for triple in matched_triples_extended:
                url = ""
                if triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples2_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str_extended += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"  
            f.write(triples_str_extended)
        
        with open(os.path.join(path_to_save, f"gold_matched_triples_extended{i}_"+type+".nt"), "w") as f:
            triples_str_gold_extended = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples_gold_extended)
            f.write(triples_str_gold_extended)
        with open(os.path.join(path_to_save, f"gold_matched_triples_extended{i}_"+type+".nq"), "w") as f:
            triples_str_gold_extended = ""
            for triple in matched_triples_gold_extended:
                url = ""
                if triples_gold_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples_gold_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"              
            f.write(triples_str_gold_extended)
        
        with open(os.path.join(path_to_save, f"matched_triples_answer{i}_"+type+".nt"), "w") as f:
            triples_str_answer = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples_answer)
            f.write(triples_str_answer)
        with open(os.path.join(path_to_save, f"matched_triples_answer{i}_"+type+".nq"), "w") as f:
            triples_str_answer = ""
            for triple in matched_triples_answer:
                url = ""
                if triples_answer_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples_answer_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str_answer += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"  
            f.write(triples_str_answer)
        
        with open(os.path.join(path_to_save, f"matched_triples_answer_extended{i}_"+type+".nt"), "w") as f:
            triples_str_answer_extended = '\n'.join(f"{triple[0]} {triple[1]} {triple[2]} ." for triple in matched_triples_answer_extended)
            f.write(triples_str_answer_extended)

        with open(os.path.join(path_to_save, f"matched_triples_answer_extended{i}_"+type+".nq"), "w") as f:
            triples_str_answer_extended = ""
            for triple in matched_triples_answer_extended:
                url = ""
                if triples_answer_url_dic_.get((triple[0], triple[1], triple[2]), None) is not None:
                    url = " " + triples_answer_url_dic_.get((triple[0], triple[1], triple[2]), None) + " "
                triples_str += f"{triple[0]} {triple[1]} {triple[2]}{url} .\n"  
            f.write(triples_str_answer_extended)      

        return matched_triples,matched_triples_gold, matched_triples_extended, matched_triples_gold_extended, matched_triples_answer, matched_triples_answer_extended
    

    def parse_nt_string(self, nt_content: str) -> tuple[List[Triple], set[str]]:
        """
        Parse a simple NT-like string (e.g., 'A B C .') into a list of triples.
        Assumes each line is: subject predicate object .
        """
        if len(nt_content) == 0:
            return [], set()
        triples = []
        entities = set()
        for line in nt_content.strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 4 or parts[-1] != '.':
                print(f"Skipping malformed line: {line}")
                continue
            subject = parts[0]
            predicate = parts[1]
            object_ = ' '.join(parts[2:-1])  # allow object to have spaces
            triples.append((subject, predicate, object_))
            entities.add(subject)
            entities.add(object_)
        return triples, entities

    def parse_nq_string(self, nt_content: str) -> List[Triple]:
        """
        Parse a simple NQ-like string (e.g., 'A B C D .') into a list of triples.
        Assumes each line is: subject predicate object url .
        """
        if len(nt_content) == 0:
            return [], {}, set()
        triples = []
        url_dict = {}
        entities = set()
        for line in nt_content.strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 5 or parts[-1] != '.':
                print(f"Skipping malformed line: {line}")
                continue
            subject = parts[0]
            predicate = parts[1]
            object = parts[2]
            url_ = ' '.join(parts[3:-1])  # allow object to have spaces
            triples.append((subject, predicate, object, url_))
            url_dict[(subject, predicate, object)] = url_
            entities.add(subject)
            entities.add(object)
        return triples, url_dict, entities


    def get_related_triples_by_exact_match_entities(self, triples1, triples2, implications):
        """
        Find exact matches of entities between two sets of triples.
        
        Parameters:
            set_a (str): The first set of triples in .nt format.
            set_b (str): The second set of triples in .nt format.
            
        Returns:
            List[str]: A list of matched entities.
        """

        # Extract heads and tails from both lists
        heads1 = {head for head, _, _ in triples1}
        tails1 = {tail for _, _, tail in triples1}
        for head in list(heads1):
            if implications.get(head, None) is not None:
                implied_list = implications[head]
                for implied in implied_list:
                    heads1.add(implied)
        for tail in list(tails1):
            if implications.get(tail, None) is not None:
                implied_list = implications[tail]
                for implied in implied_list:
                    tails1.add(implied)

        heads2 = {head for head, _, _ in triples2}
        tails2 = {tail for _, _, tail in triples2}

        
        # Find common entities
        common_heads = heads1.intersection(heads2)
        common_tails = tails1.intersection(tails2)
        
        # Filter triples with common head/tail
        matched_triples = [triple for triple in triples2 if triple[0] in common_heads or triple[2] in common_tails]
        return matched_triples
    
    def get_related_triples_by_text_embedd_match_entities(self, triples1, triples2,implications):
        """
        Find triples in triples2 that have entities matching with triples1 using text embeddings.
        
        Parameters:
            triples1 (List[Triple]): The first set of triples.
            triples2 (List[Triple]): The second set of triples.
            
        Returns:
            List[Triple]: A list of matched triples.
        """
        # Convert triples to strings for LLM processing
        #heads1 = { f"{head}"+ "-" + f"{relation}" for head, relation, tail in triples1}
        #heads2 = { f"{head}"+ "-" + f"{relation}" for head, relation, tail in triples2}

        #tails1 = {f"{tail}"+ "-" + f"{relation}" for head, relation, tail in triples1}
        #tails2 = {f"{tail}"+ "-" + f"{relation}" for head, relation, tail in triples2}
        
                # Extract heads and tails from both lists
        heads1 = {head for head, _, _ in triples1}
        tails1 = {tail for _, _, tail in triples1}
        if isinstance(implications, list): # implications is read from json file, but sometimes saved as list when data is empty, converting it here to dict 
            print("Implications data is a list, converting to empty dict.")
            print("Original implications data:", implications)
            converted_implications = {}
            implications = converted_implications

            
        for head in list(heads1):
            if implications.get(head, None) is not None:
                implied_list = implications[head]
                for implied in implied_list:
                    heads1.add(implied)
        for tail in list(tails1):
            if implications.get(tail, None) is not None:
                implied_list = implications[tail]
                for implied in implied_list:
                    tails1.add(implied)
        
        if len(triples2[0]) == 4:
            triples2 = [(head, relation, tail) for head, relation, tail, url in triples2]
        #heads2 = {head for head, _, _ in triples2}
        #tails2 = {tail for _, _, tail in triples2}
        #
        # model_name="Qwen/Qwen3-Embedding-8B" Qwen/Qwen3-Embedding-0.6B all-MiniLM-L6-v2
        #q_rag = QwenFaissRAG(model_name="Qwen/Qwen3-Embedding-0.6B",chunk_size = 512, chunk_overlap = 0, top_k = 1) # chunk_overlap = chunk_size // 2
        #texts = list(heads1.union(tails1))    # ["The Eiffel Tower is in Paris.", "Mount Everest is the tallest mountain."]
        #q_rag.index_chunks(texts)
        #
        #common_tails = set() # to store common tails
        #common_heads = set() # to store common heads
        # Filter triples and include those only with common head/tail
        #for tail2 in tails2:
        #    retrieved_nodes = q_rag.retrieve(tail2) # # this only gives one, must retreive equivalends , all those that match to a score.
        #    #print("Retrieved Nodes for tail1:", retrieved_nodes)
        #    # Output the retrieved nodes
        #    for node in retrieved_nodes:
        #        common_heads.add(node) # add the retrieved node to common heads
        #        #print(node)
        #for head2 in heads2:
        #    retrieved_nodes = q_rag.retrieve(head2) #q_rag.retrieve("Where is the Eiffel Tower?")
        #    #print("Retrieved Nodes for head1:", retrieved_nodes)
        #    # Output the retrieved nodes
        #    for node in retrieved_nodes:
        #        #print(node)
        #        common_tails.add(node) # add the retrieved node to common tails

        # Extract heads and tails from both lists
        # Find common entities
        #common_heads = heads1.intersection(heads2)
        #common_tails = tails1.intersection(tails2)
        #common_heads = set(common_heads)
        #common_tails = set(common_tails)
        # Filter triples with common head/tail
        matched_triples = []
        matched_entities = set()
        for triple2 in triples2:
            if triple2 in matched_triples:
                continue
            for head1 in heads1:
                if self.embedd_sim.are_same(triple2[0], head1):
                    if triple2 not in matched_triples:
                        matched_triples.append(triple2)
                        matched_entities.add(head1)
                        matched_entities.add(triple2[0])                   
                    break
                if self.embedd_sim.are_same(triple2[2], head1):
                    if triple2 not in matched_triples:
                        matched_triples.append(triple2)
                        matched_entities.add(head1)
                        matched_entities.add(triple2[2])                     
                    break
            for tail1 in tails1:    
                if self.embedd_sim.are_same(triple2[0], tail1):
                    if triple2 not in  matched_triples:
                        matched_triples.append(triple2)
                        matched_entities.add(tail1)
                        matched_entities.add(triple2[2]) 
                    break
                if self.embedd_sim.are_same(triple2[2], tail1):
                    if triple2 not in  matched_triples:
                        matched_triples.append(triple2)
                        matched_entities.add(tail1)
                        matched_entities.add(triple2[2]) 
                    break
        self.embedd_sim.save_cache()
        #matched_triples = [triple for triple in triples2 if triple[0] in set(common_heads) or triple[2] in common_tails]
        return matched_triples, matched_entities
    
    def extended_by_one_hop(self, matched_triples, triples2): # assuming triples2 is the evidence KG
        # now extend matched_triples with one hop more of matching entities
        for triple in matched_triples:
            if len(triple) == 4:
                head, relation, tail, url = triple
            else:
                head, relation, tail = triple
            for triple2 in triples2:
                if len(triple2) == 4:
                    head2, relation2, tail2, url = triple2
                else:
                    head2, relation2, tail2 = triple2
                if head == head2 or head == tail2 or tail == head2 or tail == tail2:
                    if triple2 not in matched_triples:
                        matched_triples.append(triple2)
        return matched_triples

    def steiner_tree_clustering(self, init_matched_triples, exnteded_one_hop_matched_triples, terminal_entities= None):
        if len(init_matched_triples) == 0:
            print("No initial matched triples, skipping Steiner tree clustering.")
            return []
        # now reduce the matched triples to stiner tree over the knowledge graph
        G = nx.Graph()
        for triple in exnteded_one_hop_matched_triples:
            if len(triple) == 4:
                head, relation, tail, url = triple
            else:
                head, relation, tail = triple
            G.add_edge(head, tail, relation=relation)
        
        steiner_net = SteinerNet(G)
        terminals = set()
        if terminal_entities is not None:
            for triple in exnteded_one_hop_matched_triples:
                if len(triple) == 4:
                    head_2, relation_2, tail_2, url = triple
                else:
                    head_2, relation_2, tail_2 = triple
                if head_2 in terminal_entities:
                    terminals.add(head_2)
                if tail_2 in terminal_entities:
                    terminals.add(tail_2)
            #terminals = terminal_entities
        
            terminals_ = set()
            for triple2 in init_matched_triples:
                if len(triple2) == 4:
                    head, relation, tail, url = triple2
                else:
                    head, relation, tail = triple2
                terminals_.add(head)
                terminals_.add(tail)
            print("Number of terminals for Steiner tree and entites in matched entities : ", len(terminals), len(terminals_))

        steiner_tree = steiner_net.steinertree(list(terminals),'ASP',parallel= False,  n_processes=4) # 'ASP  , repeats=1, optimize=True MEXA
        steiner_edges = set(steiner_tree.edges())
        steiner_triples = []
        for head, tail in steiner_edges:
            relation = G[head][tail]['relation']
            steiner_triples.append((head, relation, tail))
            steiner_triples.append((tail, relation, head))
        # intersect steiner_triples with matched_triples
        matched_triples_2 = [triple for triple in exnteded_one_hop_matched_triples if triple in steiner_triples]
        print("Reduced matched triples from ", len(exnteded_one_hop_matched_triples), " to ", len(matched_triples_2), " using Steiner tree.")
        #print(len(steiner_triples), " triples in Steiner tree.")
        #print("Matched triples after Steiner tree: ", matched_triples_2)
        #print("steiner triples: ", steiner_triples)

        # Visualize the result
        #import matplotlib.pyplot as plt
        #nx.draw(steiner_tree, with_labels=True)
        #plt.show()
        return matched_triples_2


    def prune_graph_nodes_from_a_distance(self, init_triples, cut_range, terminal_entities):
        # build graph
        G = nx.Graph()
        for triple in init_triples:
            if len(triple) == 4:
                head, relation, tail, url = triple
            else:
                head, relation, tail = triple
            G.add_edge(head, tail, relation=relation)
        # find all nodes within cut_range from terminal_entities
        nodes_to_keep = set()
        for entity in terminal_entities:
            try:
                lengths = nx.single_source_shortest_path_length(G, entity, cutoff=cut_range)
            except nx.NodeNotFound:
                #print(f"Entity {entity} not found in graph during pruning.")
                continue
            for node, length in lengths.items():
                if length <= cut_range and length > 0:
                    nodes_to_keep.add(node)
        # now filter triples
        pruned_triples = []
        for triple in init_triples:
            if len(triple) == 4:
                head, relation, tail, url = triple
            else:
                head, relation, tail = triple
            if head in nodes_to_keep or tail in nodes_to_keep:
                pruned_triples.append(triple)
        print("Pruned triples from ", len(init_triples), " to ", len(pruned_triples), " using distance ", cut_range)
        return pruned_triples

    def get_entity_matching_by_llm(self, triples1):
        if self.llm is None:
            from llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller import LLMCaller
            self.llm = LLMCaller() # initialize the LLM caller if not already initialized

        triples1_str = '\n'.join(f"{h} {r} {t} ." for h, r, t in triples1)
        matching_triple_prompt =  f"""
        Task: Your task is to find entites in the triples that are the same
        Rules: 
        1. Use entity matching between these entites in the triples. For matching entities use their meaning and shape of their name. consider their different variations.
        3. Add one tuple to output for those entites that have several representations, like different names but same meaning, that triple looks like: matched_entity_1  matched_entity_2 , do not include xxx  xxx , when head and tail are exactly same text.
        Task description: the answer must include just tuples and nothing else. 
        Task Input: here is set of pairs:
        {triples1_str}
        """

        
        #print("prompt: ", matching_triple_prompt)
        try:
            response = self.llm._call(matching_triple_prompt)#invoke
        except Exception as e:
            print("Error calling LLM: ", e)
            return "", []
        print("llm response", response)
        print()
        pairs = response.split("\n")
        pairs_out = []
        for pair in pairs:
            #print (triple, triple.split(" "))
            pair = pair.replace(",", "") 
            pair = pair.replace("(", "") 
            pair = pair.replace(")", "") 
            if pair.strip():  # Check if the line is not empty
                pair_raw = pair.split(" ")
                if len(pair_raw) < 2:
                    print("triple is too short: ", pair_raw)
                    continue
                
                print(pair_raw)
                head, tail = pair_raw[0:2]
                tail =tail.split(".")[0] # remove the dot at the end
                       
                pairs_out.append((head, tail))
        return pairs_out
    
    def get_related_triples_by_llm(self, triples1, triples2, implications):
        if self.llm is None:
            from egrag.egrag.llm_validator.src.pipeline.m1_kg_extraction.utilty.LLMCaller import LLMCaller
            self.llm = LLMCaller() # initialize the LLM caller if not already initialized

        triples1_str = '\n'.join(f"{h} {r} {t} ." for h, r, t in triples1)
        triples2_str = '\n'.join(f"{h} {r} {t} ." for h, r, t in triples2)
        matching_triple_prompt =  f"""
        Task: Your task is to retrieve triples in second set that are related to entites in set one
        Rules: 
        1. Use entity matching between these sets. For matching entities use their meaning and shape of their name. 
        2. The matched triples must have a common entity as the head or tail of triples in any of the two sets. Consider different variations of matched entites.
        3. as output retrieve any triple from the second set that includes any of entites that were common between the two sets, consider all variations of matched entites, and include all triples with different equivalents.
        4. Add one triple to output for those entites that have several representations, like different names but same meaning, that triple looks like: matched_entity_1 is_same_as matched_entity_2 , do not include xxx same_as xxx , when head and tail are exactly same text.
        5. from the output filter out those triples that are in the first input triple set but not in the second input set.
        Task description: the answer must include just triples and nothing else. 
        6. consider these list of implications for important entites, for each entity if you found that list associated in here, they mean the same with the entity.  
        {implications}   
        Task Input: here first set of triples:
        {triples1_str}
        and second set:
        {triples2_str}
        """

        
        #print("prompt: ", matching_triple_prompt)
        try:
            response = self.llm._call(matching_triple_prompt)#invoke
        except Exception as e:
            print("Error calling LLM: ", e)
            return "", []
        print("llm response", response)
        print()
        triples = response.split("\n")
        entites = []
        relations = []
        triples_nt = []
        for triple in triples:
            #print (triple, triple.split(" "))
            triple = triple.replace(",", "") 
            triple = triple.replace("(", "") 
            triple = triple.replace(")", "") 
            if triple.strip():  # Check if the line is not empty
                triple_raw = triple.split(" ")
                if len(triple_raw) < 3:
                    print("triple is too short: ", triple_raw)
                    continue
                
                print(triple_raw)
                head, relation, tail = triple_raw[0:3]
                tail =tail.split(".")[0] # remove the dot at the end
                       
                triples_nt.append((head, relation, tail))
                
                #triples_nt.append(f"{head} {relation} {tail}")## Convert the triples to the .nt format
                #entites.append(head)
                #entites.append(tail)
                #relations.append(relation)
        # Filter triples with common head/tail
        return triples_nt



if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser("input file name and output file name ")
    parser.add_argument("--input_dir", default= "", help="path to the input file", type=str)
    parser.add_argument("--output_dir",default="", help="path to the output dir", type=str)
    parser.add_argument("--type",default="text_embedd", help="defines the method to do value can be one of the three: llm or text_embedd or exact", type=str)
    parser.add_argument("--n",default=None, help="defines the from-to range number of (claim)queries and evidence reasoning to process.", type=str)
    parser.add_argument("--index", default=None, nargs="+", help="list of row indices in the tabular db to process, e.g., --index 0 1 2 3", type=int)
    parser.add_argument(
        "--embedd-threshold",
        default=0.72,
        type=float,
        help=("Qwen cosine-similarity threshold for entity/relation matching "
              "in text_embedd mode. Default 0.72 (paper setting). Lower "
              "values (e.g. 0.65, 0.60) broaden matching and increase "
              "retrieval recall — useful when gold-mode retrieves too few "
              "triples. Very low values (< 0.55) risk noisy matches."),
    )

    args = parser.parse_args()
    
    logger.info(f"Starting with arguments: {args}")
    logger.info(f"Current working directory: {os.getcwd()}")

    range_ = []
    index = []

    if args.n:
        range_ = args.n.split("-")

    if len(range_) > 1:
        index_start = range_[0]
        index_end = range_[1]
        logger.info(f"Processing evidence and claim(query) index {index_start} to {index_end}.")
        index = list(range(int(index_start),int(index_end)+1))
    
    elif args.index:
        
        index = [str(i) for i in args.index]    
        if len(index) < 1:
            exception_message = "Number of queries (claims) to process given by --index must be at least 1."
            logger.error(f"Error processing indices: {exception_message}")
            raise ValueError(exception_message)
            
    else:
        exception_message= "Number of queries (claims) to process given by --n must be a positive number"
        logger.error(exception_message)
        raise ValueError(exception_message)
    
    retriever = retrieve_related_kg_triples(embedd_threshold=args.embedd_threshold)
    logger.info(f"Qwen embedd_threshold set to {args.embedd_threshold}")
    for i in index: # could be range(0,10) for all 10 claims
        #retriever.get_save_matched_kg_triples("exact", path_to_read,path_to_save_exact, i)
        #retriever.get_save_matched_kg_triples("text_embedd", path_to_read, path_to_save_embedd, i) #         #todo: continue here with separation the enites from relations and retreiving the triples
        retriever.get_save_matched_kg_triples(args.type, args.input_dir, args.output_dir, i) # todo testing
