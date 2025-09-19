import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,roc_auc_score

df=pd.read_csv("WELFake_Dataset.csv")
df['title']=df['title'].fillna("")
df['text']=df['text'].fillna('')
df['content']=(df['title']+" "+df['text']).str.strip()#移除整欄字串(.str)頭尾空白(.strip())
df['label']=df['label']

def basic_clean(s)->str:
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+", " ", s)
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

df["content"]=df["content"].apply(basic_clean)
df['word_count']=df["content"].str.split().apply(len) #split->依照空白（預設）切分成一個「單字 list
df=df[(df["word_count"]>=5)&(df['word_count']<=5000)]

#切資料
x=df['content'].values
y=df['label'].values
x_train,x_temp,y_train,y_temp=train_test_split(
    x,y,test_size=0.2,random_state=42,stratify=y
)
x_valid,x_test,y_valid,y_test=train_test_split(
    x_temp,y_temp,test_size=0.5,random_state=42,stratify=y_temp
)

#==========模型訓練==========
#STEP 1 特徵工程:
#1.1  建向量化器
vectorizer=TfidfVectorizer(
    max_features=100000,     #最多保留 100,000 個詞彙特徵
    ngram_range=(1,2),       #1-gram = 單字詞，例如 "fake"，2-gram = 連續兩個詞，例如 "fake news"
    stop_words="english",    #移除英文停用詞
    sublinear_tf=True        #避免高頻詞（例如 "news"）影響過大，讓模型更穩定
)
#將文字轉換成 TF-IDF 數值特徵向量
#1.2 擬合與轉換[訓練]資料
x_train_vec=vectorizer.fit_transform(x_train)
#1.3 轉換[驗證]資料
x_valid_vec=vectorizer.transform(x_valid)   #只用 transform，不用 fit！,因為詞彙表已經在 X_train 上學好

#Step 2 建立模型-->分類器      [調參就是在這裡]
clf=LogisticRegression(
    #都是分類器的核心設定
    max_iter=200,  #訓練時迭代200次
    C=2.0,   #正則化強度(C越大，限制愈少，模型更容易過擬合)
    solver="liblinear"   #用哪一種演算法 
)
#Step 3 訓練模型-->分類器可以記住詞向量特徵，看出哪個傾向FAKE哪個是REAL
clf.fit(x_train_vec,y_train)

#Step 4 驗證:用訓練好的分類器在驗證集做預測與機率輸出
y_pred=clf.predict(x_valid_vec)   #類別預測(是1還是0)->要開始測試模型可不可以判斷正確
y_prob=clf.predict_proba(x_valid_vec)[:,1]   #屬於[正類]的機率-->有多少信心可以把握是判斷確的答案


#驗證模型效果
print(classification_report(y_valid, y_pred, digits=4))   #輸出模型在驗證集的表現

print(f"ROC-AUC: {roc_auc_score(y_valid, y_prob):.4f}")    #:4f是 [:]開始格式設定、[.4]保留小數點後4位、[f]福點數(float)格式輸出
#到這邊用驗證集做出來的結果就很OK

#Step 5 使用test集做成績報告
x_test_vec=vectorizer.transform(x_test)

y_test_pred=clf.predict(x_test_vec)
y_test_prob=clf.predict_proba(x_test_vec[:,1])   #[:,1]代表取「第 1 欄

print(classification_report(y_test, y_test_pred, digits=4))
print(f"Test ROC-AUC: {roc_auc_score(y_test, y_test_prob):.4f}")