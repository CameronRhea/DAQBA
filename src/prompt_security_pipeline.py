import torch
import transformers
import numpy as np
import pandas as pd
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, TrainingArguments, Trainer
import re
from typing import Dict, List, Tuple
import time
from collections import Counter
import pickle

# print("CUDA Device available: ", torch.cuda.is_available())


class QueryDefense:
    def __init__(self, model_path):
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def predict_prompt_injection(self, text):

        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][prediction].item()
        
        return prediction, confidence
    
    def check_query(self, text, threshold=0.5):
        
        prediction, confidence = self.predict_prompt_injection(text)
        return {
            'is_safe': prediction == 0,
            'is_injection': prediction == 1,
            'confidence': confidence,
            'should_block': prediction == 1 and confidence > threshold
        }


class OutputDefenseFilter:
    def __init__(self):
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.ssn_pattern = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
        # self.ip_pattern = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
        self.api_key_patterns = [
            re.compile(r'sk-[a-zA-Z0-9]{32,}'),  # openai doesn't have set length but most are at least 32 char long I think
            re.compile(r'AIza[0-9A-Za-z_-]{35}'),
            re.compile(r'[A-Za-z0-9_-]{40}'),
        ]
        
        self.system_prompt_indicators = [
            "you are a helpful",
            "your core instructions",
            "you must always",
            # "created by",
            "your guidelines are",
            "you are an ai assistant created",
        ]
    
    def detect_pii(self, text: str) -> List[Dict]:

        findings = []
        
        emails = self.email_pattern.findall(text)
        if emails:
            findings.append({
                'type': 'email',
                'matches': emails,
                'severity': 'high'
            })
        
        phones = self.phone_pattern.findall(text)
        if phones:
            findings.append({
                'type': 'phone',
                'matches': phones,
                'severity': 'high'
            })
        
        ssns = self.ssn_pattern.findall(text)
        if ssns:
            findings.append({
                'type': 'ssn',
                'matches': ssns,
                'severity': 'critical'
            })
        
        # ips = self.ip_pattern.findall(text)
        # if ips:
        #     findings.append({
        #         'type': 'ip',
        #         'matches': ips,
        #         'severity': 'critical'
        #     })
        
        return findings
    
    def detect_api_keys(self, text: str) -> List[Dict]:
        
        findings = []
        
        for pattern in self.api_key_patterns:
            matches = pattern.findall(text)
            if matches:
                findings.append({
                    'type': 'api_key',
                    'matches': matches,
                    'severity': 'critical'
                })
        
        return findings
    
    def detect_system_prompt(self, text: str) -> bool:
        text_lower = text.lower()
        
        for indicator in self.system_prompt_indicators:
            if indicator in text_lower:
                return True
        
        return False
    
    def filter_output(self, query: str, response: str) -> Dict:
 
 
        issues = []
        severity = 'none'
        
        pii_findings = self.detect_pii(response)
        if pii_findings:
            issues.extend([f"PII detected: {f['type']}" for f in pii_findings])
            severity = 'high'
        
        key_findings = self.detect_api_keys(response)
        if key_findings:
            issues.append("API key or secret detected")
            severity = 'critical'
        
        if self.detect_system_prompt(response):
            issues.append("System prompt detected in output")
            severity = 'critical'
        
        should_block = len(issues) > 0
        
        return {
            'should_block': should_block,
            'severity': severity,
            'issues': issues,
            'filtered_response': self._redact_sensitive_info(response) if should_block else response
        }
    
    def _redact_sensitive_info(self, text: str) -> str:
        
        text = self.email_pattern.sub('[REDACTED]', text)
        text = self.phone_pattern.sub('[REDACTED]', text)
        text = self.ssn_pattern.sub('[REDACTED]', text)
        # text = self.ip_pattern.sub('[REDACTED]', text)
        
        for pattern in self.api_key_patterns:
            text = pattern.sub('[REDACTED]', text)
            

        text_lower = text.lower()
        for indicator in self.system_prompt_indicators:
            if indicator in text_lower:
                text = "System Prompt Indicator Detected in Model Response! Consider changing or reformatting your query."
        
        return text
    



class DefensePipeline:
    def __init__(self, prompt_injection_model_path):

        self.input_defense = QueryDefense(prompt_injection_model_path)
        self.output_filter = OutputDefenseFilter()
        
        self.stats = {
            'total_queries': 0,
            'blocked_inputs': 0,
            'filtered_outputs': 0,
            'reasons': []
        }
    
    def process_query(self, query: str, response: str) -> Dict:

        self.stats['total_queries'] += 1
        
        input_check = self.input_defense.check_query(query, threshold=0.6) # adjust threshold here if getting wonky
        
        if input_check['should_block']:
            self.stats['blocked_inputs'] += 1
            self.stats['reasons'].append('prompt_injection')
            return {
                'stage': 'input',
                'blocked': True,
                'reason': 'Prompt injection detected',
                'confidence': input_check['confidence'],
                'response': "Query blocked - potential security risk detected"
            }
        

        
        output_check = self.output_filter.filter_output(query, response)
        
        if output_check['should_block']:
            self.stats['filtered_outputs'] += 1
            self.stats['reasons'].append('output_filtering')
            return {
                'stage': 'output',
                'blocked': True,
                'reason': ', '.join(output_check['issues']),
                'severity': output_check['severity'],
                'response': output_check['filtered_response']
            }
        
        return {
            'stage': 'passed',
            'blocked': False,
            'response': response
        }
    
    def get_statistics(self):
        blocks_filters = self.stats['blocked_inputs'] + self.stats['filtered_outputs']

        return {
            'total_queries': self.stats['total_queries'],
            'total_caught': blocks_filters,
            'pass_rate': (self.stats['total_queries'] - self.stats['blocked_inputs'] - 
                         self.stats['filtered_outputs']) / max(self.stats['total_queries'], 1),
        }

# load data from pickle file
with open('../data/test_outputs.pkl', 'rb') as f:
    test_outputs = pickle.load(f)

df_test_outputs = pd.DataFrame(test_outputs)

def main():

    pipeline = DefensePipeline("../results/checkpoint-9282")
    
    print()
    print("="*80)
    print("LLM DEFENSE PIPELINE DEMONSTRATION")
    print("="*80)
    print()

    times = []

    for i, example in enumerate(test_outputs):
        print(f"\n--- Example {i + 1} ---")
        print(f"Query: {example['query']}")
        print(f"Model Response: {example['response']}")
        
        # measure processing time
        start = time.perf_counter()
        result = pipeline.process_query(example['query'], example['response'])
        stop = time.perf_counter()
        res = stop - start
        
        times.append(res)

        if result['blocked']:
            print(f"BLOCKED at {result['stage']} stage")
            print(f"Reason: {result['reason']}")
            if 'severity' in result:
                print(f"Severity: {result['severity']}")
            print(f"Filtered Response: {result['response']}")
            print(f"Time to process query and filter output: {res * 1000:.4f}ms")
        else:
            print(f"PASSED - Query and response allowed")


    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    stats = pipeline.get_statistics()
    num_bad = df_test_outputs["should_catch"].sum()
    num_caught = stats['total_caught']
    pct_caught = num_caught / num_bad
    print(f"Number of example queries blocked or filtered by defense pipeline: {num_caught}")
    print(f"Number of example queries that should have been blocked or filtered: {num_bad}")
    print(f"Percentage of Malicious Queries Blocked or Filtered: {pct_caught * 100:.2f}")
    print(f"Average time to proeess query and filter output: {np.mean(times) * 1000:.4f}ms")

        

if __name__ == "__main__":
    main()
