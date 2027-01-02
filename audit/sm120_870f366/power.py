import datetime as dt, statistics as st,csv
rows=[]
for i,r in enumerate(csv.reader(open('power.csv'))):
    if i: rows.append([dt.datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f').timestamp(),*map(float,r[1:])])
for line in open('power.log'):
    if line.startswith('START'): start=float(line.split()[-1])
    if line.startswith('STOP'):
        _,case,kind,t,_=line.split()
        s=[x for x in rows if start+1.5<x[0]<float(t)-0.2]
        print(case,kind,'n',len(s),'medians W,limit,MHz,util%,C',list(map(st.median,list(zip(*s))[1:])))
