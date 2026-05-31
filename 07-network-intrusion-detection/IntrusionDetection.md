---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown}
\#Intrusion Detection
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="Jo-u_paOi5xN" outputId="6582dae9-174a-4162-f7d2-00147fe5f850"}
``` python
from google.colab import drive
drive.mount('/content/drive')
```
:::

::: {.cell .code id="Y8q_xfy6i6i3"}
``` python
import pandas as pd
import numpy as np
```
:::

::: {.cell .code id="n2muK6Q_i6oZ"}
``` python
df = pd.read_csv('/content/drive/MyDrive/Data-for-Intrusion-Detection/Wednesday-workingHours.pcap_ISCX.csv')
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="bWosrjlZi6ry" outputId="f69696ff-5dea-43ec-a6bc-81821262a4ba"}
``` python
df.columns
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":287}" id="bpHjJ6zox5nE" outputId="410b53c6-587c-4f57-aef0-ac541d4aa372"}
``` python
df.head()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":458}" id="NUmm6Zfgx_Tb" outputId="deb00d40-bc6a-437d-ad88-3eb979f3dc8c"}
``` python
df.isnull().sum()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="zVg35RjsyIWf" outputId="12dc19b0-b5ac-4005-fdd8-eade6e0b42ea"}
``` python
df.info()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":475}" id="JQ-UotdDyIZ5" outputId="a2a279bd-db0f-4a95-9eca-a9638025f7dd"}
``` python
df
```
:::

::: {.cell .code id="-0bkw-pYyInc"}
``` python
from sklearn.preprocessing import LabelEncoder
```
:::

::: {.cell .code id="CpnwIprOybmr"}
``` python
encoder = LabelEncoder()
df[' Label']=encoder.fit_transform(df[' Label'])
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":287}" id="mV2d1Nn2ybqH" outputId="d751ce73-743e-44ff-b365-e206cb6a542d"}
``` python
df.head()
```
:::

::: {.cell .code id="Xqp__fKbzBKR"}
``` python
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.model_selection import train_test_split
```
:::

::: {.cell .code id="C0wx3wl4zBNF"}
``` python
Target= ' Label'
X = df.loc[:, df.columns != Target]
y = df.loc[:,Target]
```
:::

::: {.cell .code id="IXr1cIMPzBQj"}
``` python
from sklearn.impute import SimpleImputer
lower_bound=0
upper_bound=100
X_clipped = np.clip(X, lower_bound, upper_bound)
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X_clipped)
```
:::

::: {.cell .code id="cj64UBayzgvm"}
``` python
selector = SelectKBest(score_func=chi2, k=10)
selector.fit(X_imputed, y)
selected_features = selector.get_support(indices=True)
X_new = X_imputed[:, selected_features]
X_new_train, X_test, y_train, y_test = train_test_split(X_new, y, test_size=0.25)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="TPwqcYB0zlx8" outputId="6f6b9b09-f1f4-4e7e-b042-a264bfbd7a96"}
``` python
print(selected_features)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="yBTm2Vugzl0w" outputId="fc37d18c-f9c8-4e35-daa0-a17138f86873"}
``` python
X_new
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="Trdr1kQVzl4T" outputId="8ecade89-2935-42ae-b797-11dcbc238351"}
``` python
y.unique()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":80}" id="YHby1hjRzycF" outputId="f9a228b4-3d6b-4584-ab47-9c1b661411b7"}
``` python
from sklearn.tree import DecisionTreeRegressor
dtr=DecisionTreeRegressor()
dtr.fit(X_new_train,y_train)
```
:::

::: {.cell .code id="TI4lbIRpzynM"}
``` python
y_pred=dtr.predict(X_test)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="cKfmA8o2z-ol" outputId="0812db9a-7047-4377-c7fe-f04f112ed202"}
``` python
y_pred[:10]
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":397}" id="Jz-zE-Hk0RVv" outputId="7cc647b3-ac97-427a-b61a-e2b4e57e8687"}
``` python
y_test[:10]
```
:::

::: {.cell .code id="z-YuvUis0RZR"}
``` python
from sklearn.metrics import mean_squared_error
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="OPu0hF740Z51" outputId="3f566128-1acf-479c-bf5a-5cc7d3bad7de"}
``` python
mean_squared_error( y_test,y_pred)
```
:::

::: {.cell .code id="eYgkAHip0Z9S"}
``` python
from sklearn.ensemble import RandomForestRegressor
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":80}" id="r4yj8t3X0sBi" outputId="ae6180d0-48f8-44d6-aaad-11ee04532b5a"}
``` python
rf_reg=RandomForestRegressor(n_estimators=500 )
rf_reg.fit(X_new_train,y_train)
```
:::

::: {.cell .code id="qqtv9fbz3SXS"}
``` python
y_pred=rf_reg.predict(X_test)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="JM5dQyZE3VZT" outputId="f046bc06-8165-4f87-a99e-7658a1271a7e"}
``` python
y_pred
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":423}" id="pqc1gskI3iaU" outputId="4bb095aa-64b2-4df8-a36a-2468f72c7ed6"}
``` python
y_pred = pd.DataFrame(data=y_pred,columns=['pred'])
y_pred
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":458}" id="x-vee5ow3nq9" outputId="8b64ec5f-fe6c-4cf4-b011-fe5796fa5d9b"}
``` python
y_test
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="5JJBIJpZ3ymI" outputId="8fe159cc-7106-4981-a814-1005862d999c"}
``` python
print(mean_squared_error(y_test,y_pred))
```
:::
