import pandas as pd
import numpy as np
import glob
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import datetime
import re


class RAG:
    """
    The class allows processing different types of blocks and different queries for RAG. 
    """
    def __init__(self, args):
        self.args = args
        self.model = SentenceTransformer('sentence-transformers/LaBSE')
        
        if not args.rag_blocks_multi:
            self.blocks = self.get_blocks(args.rag_blocks_path)
        
            self.index = self.create_index(args.rag_pickle)
        else:
            self.blocks = {i: self.get_blocks(args.rag_blocks_path.replace('D', str(i))) for i in range(1, 6)}
            
            self.index = {i: self.create_index(args.rag_pickle.replace('D', str(i))) for i in range(1, 6)}
        
    def is_good_block(self, text):
        s_text = text.lower()
        if "#redirect" in s_text:
            return False
        if "#перенаправление" in s_text:
            return False
        if len(text) < 20:
            return False
        return True 
        
    def get_blocks(self, path):
        files = sorted(glob.glob(path + "/*.csv"))
        data = []
        for filename in files:
            df = pd.read_csv(filename)
            data.extend(df['text'].values)
        print("Read data", datetime.datetime.now())
        return data
    
    def create_index(self, path_pickle):
        emb_files = sorted(glob.glob(path_pickle + "*.pkl"))
        index = None
        for filename in emb_files:
            with open(filename, 'rb') as f:
                embeddings = pickle.load(f)
            if index is None:
                index = faiss.IndexBinaryFlat(embeddings.shape[1] * 8) #faiss.IndexFlatL2(embeddings.shape[1])
            index.add(embeddings)
        print("Index done", datetime.datetime.now())
        if self.args.rag_filter:
            to_filter_out = []
            new_data = []
            for i, text in enumerate(self.blocks):
                text = str(text)
                if not self.is_good_block(text):
                    to_filter_out.append(i)
                else:
                    new_data.append(text)
            self.blocks = new_data
            index.remove_ids(np.array(to_filter_out))
            print(len(self.blocks), index.ntotal, 'removed', len(to_filter_out))
            print("Filter done", datetime.datetime.now())
            
        return index
        
        
    def clean_property(self, prop):
        p = re.sub("([a-z])([A-Z])","\g<1> \g<2>", prop)
        return p

        
    def get_context_by(self, entry):
        
        queries = []
        
        for triple in entry.tripleset:
            triple['subject'] = str(triple['subject'])
            triple['object'] = str(triple['object'])
            if self.args.rag_query_type == 'entities':
                formed_query = triple['subject'] + " " + triple['object']
            elif self.args.rag_query_type == 'entsep':
                formed_query = triple['subject'].replace('_', ' ') + " " + triple['object'].replace('_', ' ')
            elif self.args.rag_query_type == 'triple':
                formed_query = triple['subject'] + " " + self.clean_property(triple['property']) + " " + triple['object']
            elif self.args.rag_query_type == 'trpsep':
                formed_query = triple['subject'].replace('_', ' ') + " " + self.clean_property(triple['property']) + " " + triple['object'].replace('_', ' ')
            elif self.args.rag_query_type == 'unionentsep':
                formed_query = [triple['subject'].replace('_', ' '), triple['object'].replace('_', ' ')]
            elif self.args.rag_query_type == 'unionent':
                formed_query = [triple['subject'], triple['object']]
            queries.append(formed_query)
        
        if self.args.rag_blocks_multi:
            if self.args.rag_query_type == 'unionentsep' or self.args.rag_query_type == 'unionent':
                queries = list(set([y for x in queries for y in x]))
            queries = [" ".join(queries)]
        
        #print("Queries", queries)
        search_embeddings = self.model.encode(queries, precision=self.args.rag_emb_precision)
        
        if self.args.rag_blocks_multi:
            num_triples = min(len(entry.tripleset), 5)
            
            D, I = self.index[num_triples].search(search_embeddings, self.args.rag_num_blocks)
            res_blocks = [self.blocks[num_triples][i] for i in I.flatten()]
        else:
            D, I = self.index.search(search_embeddings, self.args.rag_num_blocks) 
        #print("Indexes", I)
            res_blocks = [self.blocks[i] for i in I.flatten()]
        return " ".join(res_blocks)
            
        
