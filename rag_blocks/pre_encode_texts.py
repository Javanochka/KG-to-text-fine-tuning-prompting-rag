import pandas as pd
import argparse
import glob
import pickle
from sentence_transformers import SentenceTransformer

def parse_args():
    parser = argparse.ArgumentParser(description='Pre-encode blocks for RAG in a multi-gpu setting')
    parser.add_argument('--blocks-path', type=str,
                        help='path to the folder with csv files containing  block information')
    parser.add_argument('--output-path', type=str, help="path to save the resulting pkl file with encodings")
                        
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    
    files = sorted(glob.glob(args.blocks_path + "/*.csv"))
    model = SentenceTransformer("sentence-transformers/LaBSE")
    
    data = []
    for filename in files:
        id = int(filename.split('.')[-2][-1])
        print("Processing", filename, "id: ", id)
        df = pd.read_csv(filename)
        print("Data loaded")
        data = df['text'].values

        pool = model.start_multi_process_pool()
        embeddings = model.encode_multi_process(data, pool=pool, precision='ubinary', show_progress_bar=True, batch_size=4)
        model.stop_multi_process_pool(pool)
    
        print("Embeddings shape", embeddings.shape)
        with open(args.output_path + f"{id}.pkl", 'wb') as f:
            pickle.dump(embeddings, f)
