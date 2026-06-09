
from flask import Flask,render_template,redirect,request
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder,StandardScaler
import pickle as pk
app = Flask(__name__)
NAME_TYPE_SUITE_lb = pk.load(open("NAME_TYPE_SUITE_lb.pkl",'rb'))
NAME_INCOME_TYPE_lb = pk.load(open("NAME_INCOME_TYPE_lb.pkl",'rb'))
NAME_EDUCATION_TYPE_lb = pk.load(open("NAME_EDUCATION_TYPE_lb.pkl",'rb'))
NAME_FAMILY_STATUS_lb= pk.load(open("NAME_FAMILY_STATUS_lb.pkl",'rb'))
NAME_HOUSING_TYPE_lb = pk.load(open("NAME_HOUSING_TYPE_lb.pkl",'rb'))
CODE_GENDER_lb = pk.load(open("CODE_GENDER_lb.pkl",'rb'))
NAME_CONTRACT_TYPE_lb = pk.load(open("NAME_CONTRACT_TYPE_lb.pkl",'rb'))
FLAG_OWN_CAR_lb= pk.load(open("FLAG_OWN_CAR_lb.pkl",'rb'))
FLAG_OWN_REALTY_lb = pk.load(open("FLAG_OWN_REALTY_lb.pkl",'rb'))
scaler = pk.load(open("sd.pkl",'rb'))
model = pk.load(open("model.pkl",'rb'))
setData = []
@app.route("/")
def viewpage():
     # return "Hello world"
     return render_template("index.html",setData = setData ,prediction_text ="")
@app.route("/predict")
def predict():
       FLAG_OWN_CAR = request.args.get("FLAG_OWN_CAR")
       FLAG_OWN_REALTY = request.args.get("FLAG_OWN_REALTY")
       CNT_CHILDREN = request.args.get("CNT_CHILDREN")
       NAME_TYPE_SUITE = request.args.get("NAME_TYPE_SUITE")
       AMT_REQ_CREDIT_BUREAU_HOUR = request.args.get("AMT_REQ_CREDIT_BUREAU_HOUR")
       AMT_REQ_CREDIT_BUREAU_DAY = request.args.get("AMT_REQ_CREDIT_BUREAU_DAY")
       AMT_REQ_CREDIT_BUREAU_WEEK = request.args.get("AMT_REQ_CREDIT_BUREAU_WEEK")
       AMT_REQ_CREDIT_BUREAU_MON = request.args.get("AMT_REQ_CREDIT_BUREAU_MON")
       AMT_REQ_CREDIT_BUREAU_QRT = request.args.get("AMT_REQ_CREDIT_BUREAU_QRT")
       AMT_REQ_CREDIT_BUREAU_YEAR = request.args.get("AMT_REQ_CREDIT_BUREAU_YEAR")
       AMT_CREDIT = request.args.get("AMT_CREDIT")
       AMT_INCOME_TOTAL = request.args.get("AMT_INCOME_TOTAL")
       AMT_ANNUITY = request.args.get("AMT_ANNUITY")
       AMT_GOODS_PRICE = request.args.get("AMT_GOODS_PRICE")
       CNT_FAM_MEMBERS = request.args.get("CNT_FAM_MEMBERS")
       NAME_EDUCATION_TYPE = request.args.get("NAME_EDUCATION_TYPE")
       NAME_INCOME_TYPE = request.args.get("NAME_INCOME_TYPE")
       NAME_FAMILY_STATUS = request.args.get("NAME_FAMILY_STATUS")
       NAME_HOUSING_TYPE = request.args.get("NAME_HOUSING_TYPE")
       CODE_GENDER = request.args.get("CODE_GENDER")
       NAME_CONTRACT_TYPE = request.args.get("NAME_CONTRACT_TYPE")
       
       
       
       
     
       data = {
           'FLAG_OWN_CAR':FLAG_OWN_CAR, 'FLAG_OWN_REALTY':FLAG_OWN_REALTY, 'CNT_CHILDREN':CNT_CHILDREN, 
        'NAME_TYPE_SUITE':NAME_TYPE_SUITE,'AMT_REQ_CREDIT_BUREAU_HOUR':AMT_REQ_CREDIT_BUREAU_HOUR, 'AMT_REQ_CREDIT_BUREAU_DAY':AMT_REQ_CREDIT_BUREAU_DAY,
       'AMT_REQ_CREDIT_BUREAU_WEEK':AMT_REQ_CREDIT_BUREAU_WEEK, 'AMT_REQ_CREDIT_BUREAU_MON':AMT_REQ_CREDIT_BUREAU_MON,
       'AMT_REQ_CREDIT_BUREAU_QRT':AMT_REQ_CREDIT_BUREAU_QRT, 'AMT_REQ_CREDIT_BUREAU_YEAR':AMT_REQ_CREDIT_BUREAU_YEAR,'AMT_CREDIT':AMT_CREDIT
,'AMT_INCOME_TOTAL':AMT_INCOME_TOTAL
,'AMT_ANNUITY':AMT_ANNUITY
,'AMT_GOODS_PRICE':AMT_GOODS_PRICE
,'CNT_FAM_MEMBERS':CNT_FAM_MEMBERS
,'NAME_EDUCATION_TYPE':NAME_EDUCATION_TYPE
,'NAME_INCOME_TYPE':NAME_INCOME_TYPE
,'NAME_FAMILY_STATUS':NAME_FAMILY_STATUS
,'NAME_HOUSING_TYPE':NAME_HOUSING_TYPE
,'CODE_GENDER':CODE_GENDER
,'NAME_CONTRACT_TYPE':NAME_CONTRACT_TYPE}
      #  setData.append(float(data))
       pred_data = pd.DataFrame([data])
       print(pred_data)
       pred_data['NAME_TYPE_SUITE'] = NAME_TYPE_SUITE_lb.transform( pred_data['NAME_TYPE_SUITE'])
       pred_data['NAME_EDUCATION_TYPE'] = NAME_EDUCATION_TYPE_lb.transform(pred_data['NAME_EDUCATION_TYPE'])
       pred_data['NAME_FAMILY_STATUS'] = NAME_FAMILY_STATUS_lb.transform( pred_data['NAME_FAMILY_STATUS'])
       pred_data['NAME_HOUSING_TYPE'] = NAME_HOUSING_TYPE_lb.transform(pred_data['NAME_HOUSING_TYPE'])
       pred_data['NAME_CONTRACT_TYPE'] = NAME_CONTRACT_TYPE_lb.transform(pred_data['NAME_CONTRACT_TYPE'])
       pred_data['FLAG_OWN_CAR'] = FLAG_OWN_CAR_lb.transform( pred_data['FLAG_OWN_CAR'])
       pred_data['FLAG_OWN_REALTY'] = FLAG_OWN_REALTY_lb.transform(pred_data['FLAG_OWN_REALTY'])
       pred_data['CODE_GENDER'] = CODE_GENDER_lb.transform( pred_data['CODE_GENDER'])
       pred_data['NAME_INCOME_TYPE'] = NAME_INCOME_TYPE_lb.transform(pred_data['NAME_INCOME_TYPE'])

       pred_data = scaler.transform(pred_data)


       probability = model.predict(pred_data)[0][0]

       if probability >= 0.5:
        result = "Risky Customer / Loan Default"
       else:
        result = "Safe Customer / No Default"
       return render_template("index.html",FLAG_OWN_REALTY_lb = FLAG_OWN_REALTY_lb,scaler = scaler,NAME_TYPE_SUITE_lb = NAME_TYPE_SUITE_lb,NAME_EDUCATION_TYPE_lb = NAME_EDUCATION_TYPE_lb,NAME_FAMILY_STATUS_lb = NAME_FAMILY_STATUS_lb,NAME_HOUSING_TYPE_lb = NAME_HOUSING_TYPE_lb,NAME_CONTRACT_TYPE_lb = NAME_CONTRACT_TYPE_lb,FLAG_OWN_CAR_lb = FLAG_OWN_CAR_lb,CODE_GENDER_lb = CODE_GENDER_lb,NAME_INCOME_TYPE_lb = NAME_INCOME_TYPE_lb,model = model, prediction_text=result)