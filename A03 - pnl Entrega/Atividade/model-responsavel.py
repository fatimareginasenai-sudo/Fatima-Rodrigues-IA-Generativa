#------------------------------------------------------------------------------------------------------
#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
#------------------------------------------------------------------------------------------------------
import pandas as pd #lib para trabalhar com planilhas, tabelas
from sklearn.naive_bayes import MultinomialNB
import spacy #lib para trabalhar com processamento de linguagem natural
import joblib #lib para exportar e importar modelos de machine learning
from sklearn.feature_extraction.text import TfidfVectorizer #tf-idf transforma palavras em numeros
from sklearn.pipeline import make_pipeline #conecta os fluxos do processamento
from sklearn.model_selection import train_test_split #divide os dados em dados de teste e dados de treino
from sklearn.metrics import classification_report #gera um relatorio com o desempenho da classificação do modelo

#------------------------------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET
#------------------------------------------------------------------------------------------------------
print("carregando dataset...")
df = pd.read_csv("Atividade/dataset_chamados_com_responsavel.csv") #lê o arquivo de chamados com responsavel

#------------------------------------------------------------------------------------------------------
#ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
#------------------------------------------------------------------------------------------------------
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem da spacy treinado para entender a lingua portuguesa

#------------------------------------------------------------------------------------------------------
#ETAPA 4: PRE-PROCESSAMENTO DE TEXTOS
#------------------------------------------------------------------------------------------------------
def preproc(texto):
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower() #retornar todas as palavras para forma base (singular, infinitivo) e deixa todas as letras minusculas
        for token in doc
        if not token.is_punct #ignora todos os sinais de pontuação
    ])

print("processando chamados, pode levar alguns segundos")

df['texto-preproc'] = df['texto'].apply(preproc)
#aplica a função preproc na coluna "texto" e salva os textos pré-processados numa coluna nova chamada "texto-preproc"

#------------------------------------------------------------------------------------------------------
#ETAPA 5: divisão de dados em treino e teste
#------------------------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['responsável'],
    test_size=0.2
)
#divide os dados em dois grupos: x são os textos pré-processados e y são os dados de "responsável", divididos em treino (80%) e teste (20%)

#------------------------------------------------------------------------------------------------------
#ETAPA 6: CRIAÇÃO DO PIPELINE DE MACHINE LEARNING E TREINAMENTO DO MODELO
#------------------------------------------------------------------------------------------------------
model_pipeline = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB(),
)
model_pipeline.fit(X_train, y_train) #treinando o modelo

#------------------------------------------------------------------------------------------------------
#ETAPA 7: AVALIAÇÃO DO MODELO
#------------------------------------------------------------------------------------------------------
predicoes = model_pipeline.predict(X_test)
print(classification_report(y_test, predicoes))

#------------------------------------------------------------------------------------------------------
#ETAPA 8: SALVAMENTO DO MODELO TREINADO
#------------------------------------------------------------------------------------------------------
joblib.dump(model_pipeline, "Atividade/modelo_responsavel.pkl")
print("modelo_responsavel.pkl salvo na pasta Atividade")