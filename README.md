# Chatbot Baseado em Conteúdo de PDFs

## Descrição
Projeto de chatbot que responde perguntas com base no conteúdo de arquivos PDF, utilizando embeddings, busca vetorial e interface interativa.

## Tecnologias utilizadas
- Python
- PyPDF
- Sentence Transformers
- FAISS
- Streamlit

## Estrutura do projeto

inputs/
- sentencas.txt
- pdfs/

src/
- extract_text.py
- chunk_text.py
- index_documents.py
- ask.py
- app.py

vectorstore/
Base vetorial criada automaticamente

notebooks/
Experimentos e análises

## Fluxo da solução

1. Carregamento dos PDFs
2. Extração de texto
3. Quebra em chunks
4. Geração de embeddings
5. Indexação vetorial
6. Busca semântica
7. Resposta baseada nos documentos

## Como executar

Instalar dependências:

pip install -r requirements.txt

Colocar PDFs em:

inputs/pdfs/

Criar base vetorial:

python src/index_documents.py

Rodar aplicação:

streamlit run src/app.py

## Melhorias futuras

- respostas resumidas com LLM
- histórico de conversa
- citações automáticas
- suporte a múltiplos documentos
