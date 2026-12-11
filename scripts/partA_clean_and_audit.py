import pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from scipy import stats
from src.cleaning import *
ROOT=Path(__file__).resolve().parents[1]; (ROOT/'reports').mkdir(exist_ok=True)
df=pd.read_csv(ROOT/'data/orders.csv',keep_default_na=False,na_values=[''])
clean,log=clean_orders(df)
assert not clean.duplicated().any(); assert set(clean.city.unique())=={'Bengaluru','Mumbai','Delhi','Hyderabad','Pune'}
assert (clean['items']>=1).all() and (clean.distance_km.dropna()>0).all() and clean.order_ts.notna().all() and clean.order_value_inr.notna().all()
assert clean.order_ts.between(pd.Timestamp('2026-01-01'),pd.Timestamp('2026-04-30 23:59')).all()
train,test=train_test_split(clean,test_size=.2,random_state=42,stratify=clean.cancelled)
train,test=flag_outliers(train.copy(),test.copy()); ti,tei=impute_train_test(train.copy(),test.copy())
for name,d in [('train',train),('test',test),('train_imputed',ti),('test_imputed',tei)]: d.to_csv(ROOT/f'data/{name}.csv',index=False)
# concise descriptive and inferential statistics
city_weather=ti.groupby(['city','weather'],observed=False).delivery_time_min.agg(['mean','count']).reset_index()
city_weather.to_csv(ROOT/'reports/partA_city_weather.csv',index=False)
with open(ROOT/'reports/partA_data_audit.md','w') as f:
 f.write('# Part A — Data foundation and statistical audit\n\n## Cleaning log\n\n| Step | Rows | Missing cells |\n|---|---:|---:|\n')
 for z in log: f.write(f"| {z['step']} | {z['rows']} | {z['missing_cells']} |\n")
 f.write(f"| Outlier flags | train={int(train.is_value_outlier.sum())}; test={int(test.is_value_outlier.sum())} | — |\n| Imputation | train={len(ti)}; test={len(tei)} | 0 |\n\nCleaned rows: **{len(clean)}**. Statistics and imputations were learned from training data only.\n")
 f.write('\n## City/weather descriptive table\n\n'+city_weather.to_markdown(index=False)+'\n')
 # statistical tests
 clear=ti.loc[ti.weather=='clear','delivery_time_min'].sample(500,random_state=42); rain=ti.loc[ti.weather=='rain','delivery_time_min'].sample(500,random_state=42)
 sh1=stats.shapiro(clear); sh2=stats.shapiro(rain); testname='t-test' if sh1.pvalue>.05 and sh2.pvalue>.05 else 'Mann-Whitney U'; comp=stats.ttest_ind(clear,rain,equal_var=False) if testname=='t-test' else stats.mannwhitneyu(clear,rain,alternative='two-sided')
 f.write(f'\n## Weather comparison\nShapiro clear p={sh1.pvalue:.6g}; rain p={sh2.pvalue:.6g}. Selected {testname}; statistic={comp.statistic:.5f}, p={comp.pvalue:.6g}, alpha=0.05.\n')
 groups=[g.delivery_time_min.values for _,g in ti.groupby('city')]; kw=stats.kruskal(*groups); f.write(f'\n## City comparison\nKruskal-Wallis statistic={kw.statistic:.5f}, p={kw.pvalue:.6g}, alpha=0.05.\n')
 ct=pd.crosstab(ti.payment_mode,ti.cancelled); chi=stats.chi2_contingency(ct); f.write(f'\n## Payment/cancellation association\nObserved:\n\n{ct.to_markdown()}\n\nExpected:\n\n{pd.DataFrame(chi.expected_freq,index=ct.index,columns=ct.columns).to_markdown()}\n\nChi-square={chi.statistic:.5f}, p={chi.pvalue:.6g}. Association does not establish causation because confounding variables may affect both.\n')
 m=ti.delivery_time_min.mean(); se=ti.delivery_time_min.std(ddof=1)/np.sqrt(len(ti)); f.write(f'\n## Mean ETA 95% interval\nMean={m:.3f}; interval=({m-1.96*se:.3f}, {m+1.96*se:.3f}). Across repeated samples, 95% of intervals constructed this way would contain the population mean. Type I error: falsely declaring a weather effect; Type II error: missing a real weather effect.\n')
print(f'cleaned_rows={len(clean)} train={len(train)} test={len(test)}')
