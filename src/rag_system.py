from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

class AnalisadorDiariosOficiais:
    def __init__(self, pdf_path, model_name="llama2"):
        self.pdf_path = pdf_path
        self.model_name = model_name
        self.vectorstore = None
        self.llm = None
    
    def setup(self):
        """Configura o sistema de análise de Diários Oficiais"""
        print("📋 Inicializando analisador de Diários Oficiais...")
        
        # 1. Carregar PDF do Diário Oficial
        print("📄 Carregando Diário Oficial...")
        loader = PyPDFLoader(self.pdf_path)
        documents = loader.load()
        
        # 2. Dividir texto mantendo estrutura de atos
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=300  # Maior overlap para manter integridade dos atos
        )
        texts = text_splitter.split_documents(documents)
        print(f"✅ Documento dividido em {len(texts)} seções")
        
        # 3. Criar embeddings
        print("🔍 Criando representação vetorial...")
        embeddings = OllamaEmbeddings(model=self.model_name)
        
        # 4. Criar banco de dados vetorial
        self.vectorstore = FAISS.from_documents(texts, embeddings)
        
        # 5. Configurar modelo para análise jurídica
        self.llm = Ollama(
            model=self.model_name,
            temperature=0.1,  # Menos criatividade, mais precisão
            top_k=40
        )
        
        print("🎯 Analisador de Diários Oficiais pronto!")
        print("💡 Dicas de uso: pergunte sobre atos, prazos, licitações, nomeações...")
    
    def analisar(self, pergunta):
        """Analisa o Diário Oficial baseado na pergunta"""
        
        # Buscar seções relevantes
        docs = self.vectorstore.similarity_search(pergunta, k=4)
        context = "\n\n---\n\n".join([doc.page_content for doc in docs])
        
        # Prompt especializado para Diários Oficiais
        prompt = f"""
        VOCÊ É: Analista especializado em Diários Oficiais com expertise jurídico-administrativa

        DIÁRIO OFICIAL PARA ANÁLISE:
        {context}

        PROTOCOLO DE ANÁLISE:
        1. 🏛️  IDENTIFICAÇÃO: Classifique o tipo de ato (Portaria, Edital, Lei, Decreto, Nomeação, Aviso)
        2. 📋  ENTIDADES: Identifique órgãos, autoridades, empresas envolvidas
        3. ⏰  PRAZOS: Extraia datas críticas, prazos recursais, vigência
        4. 💰  VALORES: Identifique aspectos financeiros quando aplicável
        5. ⚖️  FUNDAMENTAÇÃO: Cite bases legais quando relevantes
        6. 🎯  IMPACTOS: Analise consequências práticas do ato

        CONSULTA DO USUÁRIO: {pergunta}

        FORMATO DA RESPOSTA (EM PORTUGUÊS BRASILEIRO):
        - Linguagem técnica jurídico-administrativa
        - Precisão baseada estritamente no documento
        - Estrutura clara e objetiva
        - Destaque de informações críticas
        - Identificação de obrigações e prazos

        RESPOSTA TÉCNICA:
        """
        
        resposta = self.llm.invoke(prompt)
        
        print(f"\n📌 CONSULTA: {pergunta}")
        print(f"📊 ANÁLISE: {resposta}")
        print("─" * 70)
        
        return resposta
    
    def buscar_atos_por_tipo(self, tipo_ato):
        """Busca específica por tipo de ato"""
        consulta = f"{tipo_ato} portaria decreto lei edital nomeação"
        return self.analisar(f"Liste todos os atos do tipo {tipo_ato} mencionados")

# SISTEMA PRINCIPAL
if __name__ == "__main__":
    # Configurar analisador
    analisador = AnalisadorDiariosOficiais("dom-9134-16-10-2025.pdf")
    analisador.setup()
    
    print("\n" + "="*60)
    print("🔍 SISTEMA DE ANÁLISE DE DIÁRIOS OFICIAIS")
    print("="*60)
    print("\nTipos de consultas sugeridas:")
    print("• 'Quais licitações estão abertas?'")
    print("• 'Liste as nomeações de hoje'")
    print("• 'Quais portarias foram publicadas?'")
    print("• 'Há algum edital com prazo próximo?'")
    print("• 'Quais são os atos do prefeito?'")
    print("\nDigite 'sair' para encerrar")
    print("-"*60)
    
    # Loop de interação
    while True:
        pergunta_usuario = input("\n🎯 Sua consulta: ")
        
        if pergunta_usuario.lower() in ['sair', 'exit', 'quit']:
            print("Encerrando sistema. Até logo! 👋")
            break
            
        if pergunta_usuario.strip():
            analisador.analisar(pergunta_usuario)