#------------------------------------------------------------------------------------------------------
#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS 
#------------------------------------------------------------------------------------------------------
import pandas as pd #lib para trabalhar com planilhas, tabelas
from sklearn.naive_bayes import MultinomialNB
import spacy #lib da trabalhar com processamento de linguagem natural 
import joblib #lib para exportar e importar modelos de machine learning
from sklearn.feature_extraction.text import TfidfVectorizer #tf-idf transforma palavras em numeros
from sklearn.pipeline import make_pipeline #conecta os fluxos do processamento
from sklearn.model_selection import train_test_split #divide dos dados em dados de teste e dados de treino
from sklearn.metrics import classification_report #gera um relatorio com o desempenho da classificação do modelo

#------------------------------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET
#------------------------------------------------------------------------------------------------------
print("carrregando dataset...")
df = pd.read_csv("dataset_chamados - dataset_chamados.csv") #lê o arquivo de chamados

#------------------------------------------------------------------------------------------------------
#ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAFEM DO SPACY
#------------------------------------------------------------------------------------------------------
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem da spacy treinado para entender a lingua portuguesa

#------------------------------------------------------------------------------------------------------
#ETAPA 4: PRE-PROCESSAMENTO DE TEXTOS
#------------------------------------------------------------------------------------------------------
def preproc(texto):
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower() #retornar todas as palavras para forma base (singular, infinitivo) e deicha doas as letras minusculas
        for token in doc
        if not token.is_punct #ignora todos os sinais de pontuação
    ])
#Os computadores estão funcionando!
#token.lemma o computador estar funcionar!
#_.lower() - o computador estar funcionar
#if not token.is_punct - o computador estar funcionar 

print("processando chamados, pode levar alguns segundos")

df['texto-preproc']= df ['texto'].apply(preproc)
#aplica a função preproc na coluna "texto" do dataset_chamados.xsv e salva is textos oré-processados numa coluna nova chamada "texto-preproc"

#------------------------------------------------------------------------------------------------------
#ETAPA 5: divisão de dados em treino e teste
#------------------------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
df['texto-preproc'],
df['categoria'],
test_size=0.2
)
#divide os dados em dois grupos: x são os textos da coluna "texto"e y fos dados de "categoria", eles são divididos em treino (80%) e teste (20%) do modelo ML

#------------------------------------------------------------------------------------------------------
#ETAPA 6: CRIAÇÃO DO PIPELINE DE MACHUNE LEARNING E TREINAMENTO DO MODELO
#------------------------------------------------------------------------------------------------------

model_pipeline= make_pipeline(
    TfidfVectorizer(), #
    MultinomialNB(),
)
model_pipeline.fit(X_train, y_train) #treinando do modelo

#------------------------------------------------------------------------------------------------------
#ETAPA 7: SALVAMENTO DO MODELO TREINADO
#------------------------------------------------------------------------------------------------------

joblib.dump(model_pipeline, "modelo_triagem.pkl") 