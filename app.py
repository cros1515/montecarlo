import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from simulaciones import pi_mc, integral_mc, caminata, dados, convergencia

st.set_page_config(page_title='Laboratorio Montecarlo', layout='wide')
st.title('Laboratorio de simulación de Montecarlo')
st.sidebar.header('Configuración experimental')
module = st.sidebar.radio('Experimento', ['Introducción','Estimación de π','Integración numérica','Caminata aleatoria','Ley de los grandes números','Convergencia'])
seed = int(st.sidebar.number_input('Semilla aleatoria',0,999999,42))
n = st.sidebar.select_slider('Número de muestras o pasos', options=[100,500,1000,5000,10000,50000,100000], value=1000)
fig, ax = plt.subplots(figsize=(8,4.5))
if module == 'Introducción':
    st.markdown('''El método de Montecarlo utiliza muestreo aleatorio para aproximar cantidades matemáticas. Su desarrollo histórico estuvo vinculado a investigaciones de mediados del siglo XX, incluyendo el Proyecto Manhattan y trabajos posteriores en Los Álamos. Este laboratorio estudia únicamente problemas matemáticos generales, sin modelar armas ni procesos nucleares.

Selecciona un experimento en el menú lateral. La semilla permite reproducir los resultados. Los intervalos mostrados son aproximaciones normales del 95%.''')
    plt.close(fig)
    st.stop()
elif module == 'Estimación de π':
    xy, inside, estimate = pi_mc(n,seed)
    se = 4*inside.std(ddof=1)/np.sqrt(n)
    st.latex(r'\hat\pi=4N_{interior}/N')
    a,b,c=st.columns(3)
    a.metric('π estimado',f'{estimate:.6f}'); b.metric('Error absoluto',f'{abs(estimate-np.pi):.6f}'); c.metric('Puntos interiores',int(inside.sum()))
    st.write(f'IC aproximado 95%: [{estimate-1.96*se:.6f}, {estimate+1.96*se:.6f}]')
    m=min(n,10000)
    ax.scatter(xy[:m,0],xy[:m,1],c=inside[:m],cmap='coolwarm',s=5,alpha=.6)
    t=np.linspace(0,np.pi/2,200); ax.plot(np.cos(t),np.sin(t),'k-'); ax.set_aspect('equal'); ax.set(xlabel='X',ylabel='Y',title='Muestreo en el cuadrado unitario')
    df=pd.DataFrame({'x':xy[:,0],'y':xy[:,1],'interior':inside})
elif module == 'Integración numérica':
    x,y=integral_mc(n,seed); estimate=y.mean(); se=y.std(ddof=1)/np.sqrt(n)
    st.latex(r'\int_0^1 x^2\,dx=1/3')
    a,b=st.columns(2); a.metric('Integral estimada',f'{estimate:.6f}'); b.metric('Error absoluto',f'{abs(estimate-1/3):.6f}')
    st.write(f'IC aproximado 95%: [{estimate-1.96*se:.6f}, {estimate+1.96*se:.6f}]')
    ax.plot(np.arange(1,n+1),y.cumsum()/np.arange(1,n+1)); ax.axhline(1/3,color='red',ls='--',label='Valor exacto'); ax.legend(); ax.set(xlabel='Muestras',ylabel='Integral estimada',title='Convergencia de la integral')
    df=pd.DataFrame({'x':x,'f_x':y})
elif module == 'Caminata aleatoria':
    path=caminata(n,seed); st.metric('Distancia final al origen',f'{np.linalg.norm(path[-1]):.3f}')
    ax.plot(path[:,0],path[:,1],lw=.7); ax.scatter(*path[0],label='Inicio'); ax.scatter(*path[-1],label='Final'); ax.legend(); ax.set_aspect('equal'); ax.set(xlabel='X',ylabel='Y',title='Caminata matemática en una cuadrícula')
    df=pd.DataFrame(path,columns=['x','y']); df.index.name='paso'
elif module == 'Ley de los grandes números':
    x=dados(n,seed); mean=x.cumsum()/np.arange(1,n+1)
    st.metric('Media experimental',f'{mean[-1]:.6f}'); st.write('Media teórica de un dado justo: 3.5')
    ax.plot(np.arange(1,n+1),mean); ax.axhline(3.5,color='red',ls='--',label='Media teórica'); ax.legend(); ax.set(xlabel='Lanzamientos',ylabel='Media acumulada',title='Ley de los grandes números')
    df=pd.DataFrame({'dado':x,'media_acumulada':mean})
else:
    st.caption('Este experimento utiliza tamaños fijos y 100 repeticiones independientes por tamaño; ignora el selector de muestras.')
    sizes, errors=convergencia(seed); ref=errors[0]*np.sqrt(sizes[0]/sizes)
    ax.loglog(sizes,errors,'o-',label='RMSE experimental'); ax.loglog(sizes,ref,'--',label='Referencia 1/√N'); ax.legend(); ax.set(xlabel='Muestras',ylabel='RMSE',title='Convergencia estadística de π')
    df=pd.DataFrame({'muestras':sizes,'RMSE':errors,'referencia':ref}); st.dataframe(df)
ax.grid(alpha=.2); fig.tight_layout(); st.pyplot(fig)
from io import BytesIO
buf=BytesIO(); fig.savefig(buf,format='png',dpi=200,bbox_inches='tight'); plt.close(fig)
a,b=st.columns(2)
a.download_button('Descargar gráfico PNG',buf.getvalue(),file_name='grafico.png',mime='image/png')
b.download_button('Descargar resultados CSV',df.to_csv(index=module=='Caminata aleatoria').encode(),file_name='resultados.csv',mime='text/csv')
