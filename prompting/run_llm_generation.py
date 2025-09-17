"""
The script allows running text generation based on input triples while choosing the prompting method, its parameters and whether to use RAG, with its parameters.

"""

import getpass
import os
import argparse
from collections import Counter
import re

import torch
from operator import itemgetter
import json
import transformers
from transformers import AutoTokenizer

from prompting import PromptBuilder
from tqdm import tqdm

import datetime

def parse_args():

    #arguments for model and data paths
    
    parser = argparse.ArgumentParser(description='Run text generation based on RDF, prompting or rag, allows to chose llm, dataset, type of prompt and few-shots, whether or not to use rag and its settings')
    parser.add_argument('--input-path', type=str,
                        help='path to the dataset in json mWebNLG format')
    parser.add_argument('--llm', type=str,
                        default="mistral",
                        help='Llm to use: mistral, llama or qwen')
    parser.add_argument('--mistral-key', type=str, help='Mistral API key')
    parser.add_argument('--output-path', type=str,
                        default='output.txt')
                        
                        
    #Main Arguments for prompting
    parser.add_argument('--print-ovl-shots', type=str)
    parser.add_argument('--print-rag-context', type=str)
    parser.add_argument('--fewshot-source', type=str, default='path/to/file')
    parser.add_argument('--target_lang', type=str, default='ru', help='en, ru, es, zh, ar, or fr')

    #Optional Arguments
    parser.add_argument('--context', type=str, default='paragraph', help='paragraph,rag')
    parser.add_argument('--fewshot_lang', type=str, default='ru')
    parser.add_argument('--fewshot_style', type=str, default='overlap', help='overlap, size, or random')
    parser.add_argument('--generation_technique', type=str, default='dir', help='dir, cml, or cot')
    parser.add_argument('--descriptions', type=str, default='none', help='all, properties, or none')
    parser.add_argument('--labels', action='store_true')
    parser.add_argument('--num_fewshot', type=int, default=4)
    
    #RAG Arguments
    parser.add_argument('--rag-blocks-multi', action='store_true')
    parser.add_argument('--rag-blocks-path', type=str, help="path to the folder with rag blocks")
    parser.add_argument('--rag-query-type', type=str, default='entities', help="entities,entsep,triple,trpsep,unionentsep")
    parser.add_argument('--rag-num-blocks', type=int, default=1, help="number of blocks to output for each query")
    
    parser.add_argument('--rag-pickle', type=str)
    parser.add_argument('--rag-emb-precision', type=str, default="ubinary")
    parser.add_argument('--rag-filter', action='store_true')
                        
    args = parser.parse_args()
    
    
    language_dict = {'en': 'English', 'ru': 'Russian', 'es': 'Spanish', 'zh': 'Simplified Chinese', 'ar' : 'Arabic', 'fr' : 'French'}

    args.target_language = language_dict[args.target_lang]
    args.gen_args = {'max_new_tokens': 1200, 'temperature' : 0.7, 'top_p' : 0.7}
    
    return args
        
        
        
def run_model(args, model, messages):
    prompt = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if args.llm == 'llama':
        eos_token_ids = [model.tokenizer.eos_token_id,
                        model.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
    else:
        eos_token_ids = [model.tokenizer.eos_token_id]

    with torch.inference_mode():
        outputs = model(
            prompt,
            do_sample=True,
            eos_token_id=eos_token_ids,
            **args.gen_args
        )

    #print("OUTPUTS", outputs)
    prediction = outputs[0]["generated_text"][len(prompt):]
    #print("PREDICTION", prediction)
    try:
        p = json.loads(prediction)
        return p
    except:
        pattern = r'full-text(.*?)\}'

        match = re.search(pattern, prediction, re.DOTALL)
        if match:
            captured_text = match.group(1)
        else:
            captured_text = 'ERROR ' + prediction

        captured_text = captured_text.strip(' ":\n') 

        return {'full-text': captured_text}
        
        


if __name__ == '__main__':
    print("START", datetime.datetime.now())
    print()
    args = parse_args()
    if args.llm == 'mistral':
        model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    elif args.llm == 'llama':
        model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    else:
        model_id = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
        
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    
    pipeline=transformers.pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_new_tokens=256,
        do_sample=True,
        num_return_sequences=1,
        eos_token_id=terminators)
   
   
    
    pb = PromptBuilder(args)

    with open(args.input_path, 'r') as f:
        json_data = json.load(f)
        
    outputs = []
    num = 0
    
    all_messages = []
    
    print("Start running prompting", datetime.datetime.now())
    
    for entry in tqdm(json_data['entries']):
        #num += 1
        #print(num)
        #print()
        
        if args.generation_technique == 'dir' or len(entry['modifiedtripleset']) == 1:
            messages = pb.build_prompt_dir(entry)
        elif args.generation_technique == 'cot':
            messages = pb.build_prompt_cot(entry)
        elif args.generation_technique == 'cml':
            lexes = []
            for messages in pb.build_prompt_cml_pre(entry):
                lexes.append(run_model(args, pipeline, messages)["full-text"])
                if args.do_print_check:
                    for message in messages:
                        print(message["role"])
                        print(message['content'])
                    print("Prediction:\n", lexes[-1])
            messages = pb.build_prompt_cml_post(entry, lexes)
        #messages = pb.build_prompt_dir(e)
        #print(messages)
        
        if args.print_ovl_shots:
            all_messages.append(messages)
        elif args.print_rag_context:
            all_messages.append(messages[-1])
        else:
        
            try:
                res = run_model(args, pipeline, messages)
                outputs.append(res['full-text'])
            except:
                #print(e)
                outputs.append("ERROR")
            #print(res)
            
            #if num == 5:
            #    break
            
    if args.print_ovl_shots:
        with open(args.print_ovl_shots, 'w') as f:
            json.dump(all_messages, f)
    elif args.print_rag_context:
        with open(args.print_rag_context, 'w') as f:
            json.dump(all_messages, f)
        
    else:
        
        with open(args.output_path, 'w') as f:
            for text in outputs:
                print(text.replace("\n", " ").strip(), file=f)
                
    print("Finish time", datetime.datetime.now())
    print()
    print()
    
