import os
import pandas as pd
import pyterrier as pt
import google.generativeai as genai  # For Gemini API
from openai import OpenAI  # For OpenAI API
from pyterrier.terrier.tokeniser import TerrierTokeniser

if not pt.java.started():
    pt.java.init()

tokeniser = TerrierTokeniser.english.getTokeniser()


class RAGSystem:
    def __init__(self, knowledge_base_dir, top_k=5, llm_provider='gemini', api_key=None, retrieval_model='BM25',
                 reindex=False):
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.api_key = api_key
        self.retrieval_model = retrieval_model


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

        self.index_path = './knowledge_index'
        if reindex or not os.path.exists(self.index_path):
            if os.path.exists(self.index_path):
                import shutil
                shutil.rmtree(self.index_path)
            files = [os.path.join(knowledge_base_dir, f) for f in os.listdir(knowledge_base_dir) if f.endswith('.txt')]
            iter_indexer = pt.IterDictIndexer(self.index_path, meta={'docno': 20, 'text': 512000})
            index_ref = iter_indexer.index(self._doc_iter(files))
            print("Index created or re-created.")
        else:
            index_ref = pt.IndexRef.of(self.index_path)
            print("Using existing index.")

        self.index = pt.IndexFactory.of(index_ref)

        controls = {"terrierql": "off", "parseql": "off", "parsecontrols": "off"}
        if retrieval_model == 'BM25':
            self.retriever = pt.terrier.Retriever(index_ref, wmodel='BM25', controls=controls)
        elif retrieval_model == 'TF_IDF':
            self.retriever = pt.terrier.Retriever(index_ref, wmodel='TF_IDF', controls=controls)
        elif retrieval_model == 'DPH':
            self.retriever = pt.terrier.Retriever(index_ref, wmodel='DPH', controls=controls)
        else:
            raise ValueError(f"Unsupported retrieval model: {retrieval_model}")

    def _doc_iter(self, files):
        for i, file in enumerate(files):
            with open(file, 'r', encoding='utf-8') as f:
                content = f.read()
            yield {'docno': str(i), 'text': content}

    def retrieve(self, query):
        cleaned_query = " ".join(tokeniser.tokenise(query))
        print(f"Original query: '{query}', Cleaned query: '{cleaned_query}'")
        results = self.retriever.search(cleaned_query)[:self.top_k]
        docs = []
        meta = self.index.getMetaIndex()
        for _, row in results.iterrows():
            docno = row['docno']
            docid = meta.getDocument("docno", docno)
            doc_text = meta.getItem("text", docid)
            docs.append(doc_text)
        print(f"Retrieved {len(docs)} documents for query '{query}':")
        for i, doc in enumerate(docs):
            print(f"Doc {i + 1}: {doc[:100]}...")  # Print first 100 chars for debug
        return docs

    def generate_prompt(self, query, retrieved_docs):
        context = "\n\n".join(retrieved_docs)
        prompt = f"Based on the following context, answer the question: {query}\n\nContext:\n{context}"
        return prompt

    def call_llm(self, prompt):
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
        retrieved_docs = self.retrieve(query)
        prompt = self.generate_prompt(query, retrieved_docs)
        response = self.call_llm(prompt)
        return response

    def process_queries(self, queries, output_csv='output.csv'):
        data = []
        for query in queries:
            retrieved_docs = self.retrieve(query)
            prompt = self.generate_prompt(query, retrieved_docs)
            response = self.call_llm(prompt)
            data.append({
                'query': query,
                'retrieved_info': "\n\n".join(retrieved_docs),
                'final_prompt': prompt,
                'response': response
            })
        df = pd.DataFrame(data)
        df.to_csv(output_csv, index=False)
        print(f"Results saved to {output_csv}")


if __name__ == "__main__":
    knowledge_base_dir = 'knowledge/'
    api_key = 'AIzaSyAgo1kTN2ctSQjD4HNsE2tIvalIN59rT0s'
    llm_provider = 'gemini'  # openai
    retrieval_model = 'DPH'  #'BM25', 'TF_IDF', 'DPH'
    reindex = True

    rag = RAGSystem(knowledge_base_dir, top_k=2, llm_provider=llm_provider, api_key=api_key,
                    retrieval_model=retrieval_model, reindex=reindex)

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
