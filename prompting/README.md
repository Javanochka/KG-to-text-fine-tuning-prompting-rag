## Prompting and RAG

You can find scripts to run our prompting-based methods. 

We also provide data used for few-shots information in `fewshots`, both Russian and English few-shot files.



### Examples

For the model which we call PRU/+L/D in our paper, one can run:

`python run_llm_generation.py --input-path ../testsets/kelm_e.json --llm llama --output-path outputs.txt --fewshot-source fewshots/expanded-ru-train_dev_fewshot.json --context none --labels --fewshot_style overlap`
