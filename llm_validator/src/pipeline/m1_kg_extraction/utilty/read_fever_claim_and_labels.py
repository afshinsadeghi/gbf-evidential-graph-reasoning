import csv

# read and make a dictionary from the csv file, with id as key and label and claim as values in a dictionary
def read_fever_train_claim_and_labels(path_train = "train_claim_label.csv"):

    claim_dic = {}
    label_dic = {}

    print("Reading into a dictionary from the csv file, with id as key and label and claim as values in a dictionary")
    with open(path_train, 'r') as csvfile:    
           csvFile = csv.reader(csvfile, delimiter='\t')#.__next__() # skip header
           for row in csvFile:
                #print("row: ", row)
                id_, label, claim = row
                claim_dic[id_] = claim
                label_dic[id_] = label

    print("Last id_: ", id_)
    #print("claim_dic[460]: ", claim_dic["460"])
    #print("label_dic[460]: ", label_dic["460"])

    #print("claim_dic[461]: ", claim_dic["461"])
    #print("label_dic[461]: ", label_dic["461"])

    return claim_dic, label_dic
