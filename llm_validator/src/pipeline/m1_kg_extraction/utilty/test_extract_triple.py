import llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_triple as extract_triple
import llm_validator.src.pipeline.m1_kg_extraction.utilty.read_veritec2024_datafiles as read_veritec2024_datafiles
import os

def read_veritec2024_data(self,json_path):
        #sample texts
        #text = """Hunter Biden had no experience in Ukraine or in the energy sector when he joined the board of Burisma."""
        #text = "State-of-the-art computer vision systems are trained to predict a fixed set of predetermined object categories. This restricted form of supervision limits their generality and usability since additional labeled data is needed to specify any other visual concept."
        #text ="While previous computer vision research has often scaled models by increasing the width (Mahajan et al., 2018) or depth (He et al., 2016a) in isolation, for the ResNet image encoders we adapt the approach of Tan & Le (2019) which found that allocating additional compute across all of width, depth, and resolution outperforms only allocating it to only one dimension of the model."

        # read json file in data/AVeriTeC_2024/train.json and get the text rows from it into a list
        text_data = read_veritec2024_datafiles.read_json_datafile(json_path)
        #print(text_data_test[0:10])

        print("text length: ", len(text_data))
        #text = text_data_test[0]
        #print("text: ", text)
        return text_data

def test_extract_triple():
    extractor = extract_triple()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # this data are sample fever data from the short sample of the veritec2024 dataset
    # this dataset does not have several resources per claim in its train set in contrast to the real large veritec2024 dataset
    test_json_path = os.path.join(current_dir,"..", "..", "data", "AVeriTeC_2024", "short_samples", "test.json")
    train_json_path = os.path.join(current_dir ,"..", "data", "AVeriTeC_2024","short_samples",  "train.json")
    dev_json_path = os.path.join(current_dir,"..", "data", "AVeriTeC_2024", "short_samples", "dev.json")
    test = extractor.read_veritec2024_data(test_json_path)
    train = extractor.read_veritec2024_data(train_json_path)
    dev = extractor.read_veritec2024_data(dev_json_path)

    path_to_save_train = "data/avertec2024_KGs/test"  
    index = 0
    extractor.extract_entites_and_triples_and_dbpedia_matches(train[index],index, path_to_save_train)

if __name__ == "__main__":
    test_extract_triple()