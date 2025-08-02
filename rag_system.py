import os
import sys
import pandas as pd
import pyterrier as pt
from pyterrier.measures import *
import google.generativeai as genai  # For Gemini API
from openai import OpenAI  # For OpenAI API

# Note: You need to install the required packages:
# pip install python-terrier google-generativeai openai pandas
# Also, ensure Java is installed for PyTerrier (Terrier requires Java).

# Initialize PyTerrier
if not pt.started():
    pt.init()


class RAGSystem:
    def __init__(self, knowledge_base_dir, top_k=5, llm_provider='gemini', api_key=None, retrieval_model='BM25'):
        """
        Initialize the RAG system.

        :param knowledge_base_dir: Directory containing TXT documents.
        :param top_k: Number of top documents to retrieve.
        :param llm_provider: 'gemini' or 'openai'.
        :param api_key: API key for the LLM provider.
        :param retrieval_model: Retrieval model, e.g., 'BM25', 'TF_IDF', 'DPH'.
        """
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.api_key = api_key
        self.retrieval_model = retrieval_model

        # Set up LLM client
        if self.llm_provider == 'gemini':
            if not api_key:
                raise ValueError("API key required for Gemini.")
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')  # Use appropriate model
        elif self.llm_provider == 'openai':
            if not api_key:
                raise ValueError("API key required for OpenAI.")
            self.client = OpenAI(api_key=api_key)
            self.model = 'gpt-4o-mini'  # Use appropriate model
        else:
            raise ValueError("Unsupported LLM provider.")

        # Index the knowledge base
        self.index_path = './knowledge_index'
        if not os.path.exists(self.index_path):
            files = [os.path.join(knowledge_base_dir, f) for f in os.listdir(knowledge_base_dir) if f.endswith('.txt')]
            iter_indexer = pt.IterDictIndexer(self.index_path)
            index_ref = iter_indexer.index(self._doc_iter(files))
        else:
            index_ref = pt.IndexRef.of(self.index_path)

        # Set up retrieval pipeline based on model
        if retrieval_model == 'BM25':
            self.retriever = pt.BatchRetrieve(index_ref, wmodel='BM25')
        elif retrieval_model == 'TF_IDF':
            self.retriever = pt.BatchRetrieve(index_ref, wmodel='TF_IDF')
        elif retrieval_model == 'DPH':
            self.retriever = pt.BatchRetrieve(index_ref, wmodel='DPH')
        else:
            raise ValueError(f"Unsupported retrieval model: {retrieval_model}")

    def _doc_iter(self, files):
        """Iterator for indexing documents."""
        for i, file in enumerate(files):
            with open(file, 'r', encoding='utf-8') as f:
                content = f.read()
            yield {'docno': str(i), 'text': content}

    def retrieve(self, query):
        """Retrieve top_k documents for a query."""
        results = self.retriever.search(query)[:self.top_k]
        docs = []
        for _, row in results.iterrows():
            doc_text = pt.get_index(self.retriever.index_ref).getDocumentIndex().getDocument("text", int(row['docno']))
            docs.append(doc_text)
        return docs

    def generate_prompt(self, query, retrieved_docs):
        """Generate prompt with query and retrieved docs."""
        context = "\n\n".join(retrieved_docs)
        prompt = f"Based on the following context, answer the question: {query}\n\nContext:\n{context}"
        return prompt

    def call_llm(self, prompt):
        """Call the LLM with the prompt."""
        if self.llm_provider == 'gemini':
            response = self.model.generate_content(prompt)
            return response.text
        elif self.llm_provider == 'openai':
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content

    def process_query(self, query):
        """Process a single query and return LLM response."""
        retrieved_docs = self.retrieve(query)
        prompt = self.generate_prompt(query, retrieved_docs)
        response = self.call_llm(prompt)
        return response

    def process_queries(self, queries, output_csv='output.csv'):
        """Process a list of queries and save to CSV."""
        data = []
        for query in queries:
            retrieved_docs = self.retrieve(query)
            prompt = self.generate_prompt(query, retrieved_docs)
            data.append({
                'query': query,
                'retrieved_info': "\n\n".join(retrieved_docs),
                'final_prompt': prompt
            })
        df = pd.DataFrame(data)
        df.to_csv(output_csv, index=False)
        print(f"Results saved to {output_csv}")


# Example usage
if __name__ == "__main__":
    # Replace with your details
    knowledge_base_dir = 'knowledge/'  # Directory with TXT files
    api_key = 'AIzaSyAgo1kTN2ctSQjD4HNsE2tIvalIN59rT0s'  # Gemini or OpenAI API key
    llm_provider = 'gemini'  # or 'openai'
    retrieval_model = 'BM25'  # Change to test different models: 'BM25', 'TF_IDF', 'DPH'

    rag = RAGSystem(knowledge_base_dir, top_k=5, llm_provider=llm_provider, api_key=api_key,
                    retrieval_model=retrieval_model)

    # Interactive mode
    mode = input("Enter 'single' for a single query or 'file' for a list of queries from a file: ").strip().lower()

    if mode == 'single':
        query = input("Enter your query: ").strip()
        if query:
            response = rag.process_query(query)
            print("Response:", response)
        else:
            print("No query entered.")

    elif mode == 'file':
        file_path = input("Enter the path to the queries file (txt, one query per line): ").strip()
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                queries = [line.strip() for line in f if line.strip()]
            if queries:
                output_csv = input(
                    "Enter the output CSV file name (default: rag_results.csv): ").strip() or 'rag_results.csv'
                rag.process_queries(queries, output_csv=output_csv)
            else:
                print("No queries found in the file.")
        else:
            print("File not found.")

    else:
        print("Invalid mode selected. Please run again and choose 'single' or 'file'.")

    # To test different retrieval models, reinitialize the RAGSystem with a different retrieval_model parameter.