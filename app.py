# VIP Intelligence | Responsables de los análisis: Julián Vega Castellón (churn) y Edwin Daniel Holguín Ángel (reactivación).
# Coordinación del despliegue: Daniel Holguin. Interfaz con asistencia de IA.
import json
from pathlib import Path
import html
import math
import streamlit as st
import pandas as pd
# Inferencia y validación de entradas integradas en el archivo de la aplicación.
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FILES = {'churn':'modelo_churn_vip.pkl','reactivacion':'modelo_reactivacion_vip.pkl'}
# Examples are invented, not selected from the source records. Monetary inputs use source units.
DEFAULTS = {
'churn': {'antiguedad_meses':3,'dias_activos_mes':18,'recencia_fin_mes':5,'delta_dias_activos':-3,
'deposito_mes':6000.,'retiro_mes':1200.,'tickets_mes':90,'apuesta_dep_mes':11500.,'apuesta_casino_mes':8500.,'spins_mes':250,'ggr_dep_mes':300.,'ggr_slot_mes':180.,'ggr_live_mes':-80.,'ggr_virt_mes':0.,'bono_total_mes':100.,'delta_deposito':-500.,'delta_ggr':-120.,'nivel_vip':'bronce','venia_prev':'si','cambio_nivel':'se_mantuvo','mes_mundial':'no','perfilado':'Doble Apostador Deportivas y Casino Slot','usa_bono_mes':'si'},
'reactivacion': {'meses_fuera_vip':2,'ultimo_nivel_vip':'bronce','nivel_vip_max_historico':'plata','meses_vip_historicos':3,'racha_vip_previa':2,'reactivaciones_previas':1,'dias_activos_ultimo_mes':18,'recencia_fin_ultimo_mes':5,'deposito_ultimo_mes':6000.,'retiro_ultimo_mes':1200.,'tickets_ultimo_mes':90,'apuesta_total_ultimo_mes':20000.,'spins_ultimo_mes':250,'ggr_general_ultimo_mes':400.,'bono_total_ultimo_mes':100.,'cambio_nivel_ultimo_mes':'descendio','delta_dias_activos_ultimo_mes':-3,'delta_deposito_ultimo_mes':-500.,'delta_ggr_ultimo_mes':-120.,'deposito_promedio_historico':6700.,'ggr_promedio_historico':520.,'apuesta_promedio_historico':24000.,'bono_promedio_historico':130.,'dias_activos_promedio_historico':21.}}

# Intervalos públicos de demostración: subconjuntos conservadores de los rangos
# observados. No se exportan mínimos/máximos exactos ni registros de entrenamiento.
DEMO_RANGES = {
    'churn': {
        'antiguedad_meses': (1, 9), 'dias_activos_mes': (1, 31),
        'recencia_fin_mes': (0, 25), 'delta_dias_activos': (-20, 20),
        'deposito_mes': (5000, 100000), 'retiro_mes': (0, 90000),
        'tickets_mes': (0, 12000), 'apuesta_dep_mes': (0, 1000000),
        'apuesta_casino_mes': (0, 3000000), 'spins_mes': (0, 200000),
        'ggr_dep_mes': (-70000, 80000), 'ggr_slot_mes': (-45000, 100000),
        'ggr_live_mes': (-240000, 220000), 'ggr_virt_mes': (-11000, 3000),
        'bono_total_mes': (0, 28000), 'delta_deposito': (-85000, 75000),
        'delta_ggr': (-250000, 470000),
    },
    'reactivacion': {
        'meses_fuera_vip': (1, 5), 'meses_vip_historicos': (1, 5),
        'racha_vip_previa': (1, 5), 'reactivaciones_previas': (0, 2),
        'dias_activos_ultimo_mes': (3, 31), 'recencia_fin_ultimo_mes': (0, 25),
        'deposito_ultimo_mes': (5000, 90000), 'retiro_ultimo_mes': (0, 39000),
        'tickets_ultimo_mes': (0, 12000), 'apuesta_total_ultimo_mes': (4500, 2300000),
        'spins_ultimo_mes': (0, 190000), 'ggr_general_ultimo_mes': (-24000, 220000),
        'bono_total_ultimo_mes': (0, 22000), 'delta_dias_activos_ultimo_mes': (-20, 19),
        'delta_deposito_ultimo_mes': (-44000, 39000), 'delta_ggr_ultimo_mes': (-30000, 470000),
        'deposito_promedio_historico': (5000, 57000), 'ggr_promedio_historico': (-24000, 41000),
        'apuesta_promedio_historico': (4500, 1500000), 'bono_promedio_historico': (0, 7600),
        'dias_activos_promedio_historico': (4, 31),
    },
}
COUNTS = {'antiguedad_meses', 'dias_activos_mes', 'recencia_fin_mes', 'tickets_mes',
          'spins_mes', 'delta_dias_activos', 'meses_fuera_vip', 'meses_vip_historicos',
          'racha_vip_previa', 'reactivaciones_previas', 'dias_activos_ultimo_mes',
          'recencia_fin_ultimo_mes', 'tickets_ultimo_mes', 'spins_ultimo_mes',
          'delta_dias_activos_ultimo_mes'}


def outside_demo(kind, row):
    """Devuelve atributos fuera del intervalo publicado; no certifica soporte conjunto."""
    return [f for f, (lo, hi) in DEMO_RANGES[kind].items()
            if not pd.isna(row[f]) and not lo <= float(row[f]) <= hi]


def check_history(row):
    n, streak, returns = (int(row[f]) for f in
        ('meses_vip_historicos', 'racha_vip_previa', 'reactivaciones_previas'))
    if returns == 0 and streak != n:
        raise ValueError('Sin reingresos previos, la racha debe coincidir con los meses VIP observados.')
    if returns > 0 and streak + returns > n:
        raise ValueError('La racha y los reingresos previos no son compatibles con el histórico VIP.')
    if n == 1 and row['ultimo_nivel_vip'] != row['nivel_vip_max_historico']:
        raise ValueError('Con un solo mes VIP, el nivel máximo debe coincidir con el último nivel.')
    # Un promedio histórico incluye el último mes y, cuando existe, el anterior.
    for last, avg, delta, minimum, maximum in [
        ('dias_activos_ultimo_mes', 'dias_activos_promedio_historico', 'delta_dias_activos_ultimo_mes', 1, 31),
        ('deposito_ultimo_mes', 'deposito_promedio_historico', 'delta_deposito_ultimo_mes', 0, None),
        ('ggr_general_ultimo_mes', 'ggr_promedio_historico', 'delta_ggr_ultimo_mes', None, None),
        ('apuesta_total_ultimo_mes', 'apuesta_promedio_historico', None, 0, None),
        ('bono_total_ultimo_mes', 'bono_promedio_historico', None, 0, None),
    ]:
        observed = [float(row[last])]
        if delta and streak >= 2:
            observed.append(float(row[last]) - float(row[delta]))
        # Tolerancia por redondeo del formulario a dos decimales.
        tol = 0.011 * n
        remaining = n - len(observed)
        residual = n * float(row[avg]) - sum(observed)
        if (minimum is not None and (any(v < minimum - tol for v in observed) or residual < remaining * minimum - tol)) or (maximum is not None and (any(v > maximum + tol for v in observed) or residual > remaining * maximum + tol)) or (remaining == 0 and abs(residual) > tol):
            raise ValueError(f'El promedio histórico, el último mes y su variación no son compatibles: {avg}.')

def load_bundle(kind):
    # Only load the files shipped with this app; never accept uploaded pickle files.
    return joblib.load(ROOT / FILES[kind])

def get_categories(kind,bundle):
    if kind=='churn': return bundle['categorias']
    cat=bundle['pipeline'].named_steps['prep'].named_transformers_['cat'].named_steps['ohe']
    return dict(zip(['ultimo_nivel_vip','nivel_vip_max_historico','cambio_nivel_ultimo_mes'],[list(x) for x in cat.categories_]))

def validated_row(kind,bundle,values):
    features=bundle['features']
    if set(values)!=set(features): raise ValueError('La entrada no coincide con los atributos del modelo.')
    row=dict(values)
    cats=get_categories(kind,bundle)
    for c,opts in cats.items():
        if row[c] not in opts: raise ValueError(f'Categoría inválida: {c}')
    # Validar números antes de aplicar relaciones entre atributos.
    for f in features:
        if f in cats:
            continue
        try:
            v = float(row[f])
        except (ValueError, TypeError):
            raise ValueError(f'Valor numérico inválido: {f}') from None
        structural = (kind == 'reactivacion' and f.startswith('delta_') and row['racha_vip_previa'] == 1)
        if structural and pd.isna(v):
            continue
        if not np.isfinite(v) or (f in COUNTS and not v.is_integer()):
            raise ValueError(f'Valor numérico inválido: {f}')
        if not f.startswith(('ggr_', 'delta_')) and v < 0:
            raise ValueError(f'El valor no puede ser negativo: {f}')
        row[f] = v
    if kind=='churn':
        if not (1 <= row['dias_activos_mes'] <= 31 and 0 <= row['recencia_fin_mes'] <= 30 and row['antiguedad_meses'] >= 1):
            raise ValueError('Revisa los días activos, recencia y antigüedad VIP.')
        if row['venia_prev']=='si' and row['antiguedad_meses'] < 2:
            raise ValueError('Si era VIP el mes anterior, debe tener al menos dos meses VIP.')
        if row['venia_prev']=='no':
            row['cambio_nivel']='no_aplica'
            for c in ['delta_dias_activos','delta_deposito','delta_ggr']: row[c]=0.
        elif row['cambio_nivel']=='no_aplica': raise ValueError('Si venía del mes anterior, selecciona un cambio de nivel válido.')
        if row['venia_prev']=='si' and (not 1 <= row['dias_activos_mes']-row['delta_dias_activos'] <= 31 or row['deposito_mes']-row['delta_deposito'] < 0): raise ValueError('La variación implica días activos o depósitos imposibles en el mes anterior.')
        if row['dias_activos_mes']+row['recencia_fin_mes']>31: raise ValueError('Días activos + recencia no pueden superar 31.')
        if (row['bono_total_mes']>0)!=(row['usa_bono_mes']=='si'): raise ValueError('El uso de bono debe coincidir con su importe.')
    else:
        if min(row['meses_fuera_vip'], row['meses_vip_historicos'], row['racha_vip_previa'], row['dias_activos_ultimo_mes']) < 1 or not 1 <= row['dias_activos_promedio_historico'] <= 31:
            raise ValueError('Revisa los meses y días activos del historial VIP.')
        if row['racha_vip_previa']>row['meses_vip_historicos']: raise ValueError('La racha VIP no puede superar el histórico VIP.')
        if row['reactivaciones_previas']>=row['meses_vip_historicos']: raise ValueError('Las reactivaciones anteriores deben ser menores que los meses VIP históricos.')
        ranks={'bronce':1,'plata':2,'oro':3,'diamante':4}
        if ranks[row['nivel_vip_max_historico']]<ranks[row['ultimo_nivel_vip']]: raise ValueError('El nivel máximo no puede ser menor que el último nivel.')
        if row['dias_activos_ultimo_mes']+row['recencia_fin_ultimo_mes']>31: raise ValueError('Días activos + recencia no pueden superar 31.')
        if row['racha_vip_previa']==1:
            row['cambio_nivel_ultimo_mes']='no_aplica'
            for c in ['delta_dias_activos_ultimo_mes','delta_deposito_ultimo_mes','delta_ggr_ultimo_mes']: row[c]=np.nan
        elif row['cambio_nivel_ultimo_mes']=='no_aplica': raise ValueError('Con racha de dos o más meses, selecciona un cambio de nivel válido.')
    for c in features:
        if c not in cats and not (np.isfinite(float(row[c])) or (kind=='reactivacion' and c.startswith('delta_') and pd.isna(row[c]))): raise ValueError(f'Valor numérico inválido: {c}')
    if kind == 'reactivacion':
        check_history(row)
    return row


def predict(kind,bundle,values):
    row = validated_row(kind,bundle,values)
    features = bundle['features']
    cats = get_categories(kind,bundle)
    X=pd.DataFrame([row],columns=features)
    for c,opts in cats.items():
        if kind=='churn': X[c]=pd.Categorical(X[c],categories=opts)
    model=bundle['pipeline']; idx=list(model.classes_).index(1)
    score=float(model.predict_proba(X)[0,idx]); threshold=float(bundle['umbral'])
    return {'score':score,'umbral':threshold,'clase':int(score>=threshold),'entrada':X,'fuera_demo':outside_demo(kind,row)}

st.set_page_config(page_title='VIP Intelligence',page_icon='♠',layout='wide',initial_sidebar_state='expanded')
ROOT=Path(__file__).resolve().parent
st.markdown('''<style>
.stApp {background:radial-gradient(ellipse at 86% 0%,#182d25 0%,#101816 32%,#0b1010 75%); color:#f1eee4;}
[data-testid="stSidebar"] {background:#101917;border-right:1px solid #3e4435;}
.block-container {max-width:1240px;padding-top:2.2rem;padding-bottom:3rem;}
/* Decorative sports silhouettes: football, basketball and tennis; gold line art. */
.block-container {background-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20360%20125%22%3E%3Cdefs%3E%3CclipPath%20id%3D%22football%22%3E%3Ccircle%20r%3D%2239%22%2F%3E%3C%2FclipPath%3E%3CclipPath%20id%3D%22basketball%22%3E%3Ccircle%20r%3D%2234%22%2F%3E%3C%2FclipPath%3E%3CclipPath%20id%3D%22tennis%22%3E%3Ccircle%20r%3D%2226%22%2F%3E%3C%2FclipPath%3E%3C%2Fdefs%3E%3Cg%20fill%3D%22none%22%20stroke%3D%22%23c4a56b%22%20stroke-width%3D%221.8%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cg%20transform%3D%22translate%28106%2077%29%20rotate%28-15%29%22%20opacity%3D%22.18%22%3E%3Ccircle%20r%3D%2239%22%2F%3E%3Cg%20clip-path%3D%22url%28%23football%29%22%3E%3Cpath%20d%3D%22M0%20-15%20L14%20-5%20L9%2012%20L-9%2012%20L-14%20-5%20Z%22%20fill%3D%22%23c4a56b%22%20fill-opacity%3D%22.25%22%2F%3E%3Cpath%20d%3D%22M0%20-15%20V-33%20M14%20-5%20L34%20-12%20M9%2012%20L21%2031%20M-9%2012%20L-21%2031%20M-14%20-5%20L-34%20-12%20M0%20-33%20L-20%20-34%20M0%20-33%20L20%20-34%20M34%20-12%20L38%208%20M34%20-12%20L27%20-29%20M21%2031%20L4%2039%20M21%2031%20L36%2022%20M-21%2031%20L-4%2039%20M-21%2031%20L-36%2022%20M-34%20-12%20L-38%208%20M-34%20-12%20L-27%20-29%22%2F%3E%3C%2Fg%3E%3C%2Fg%3E%3Cg%20transform%3D%22translate%28202%2062%29%20rotate%28-18%29%22%20opacity%3D%22.19%22%3E%3Ccircle%20r%3D%2234%22%2F%3E%3Cg%20clip-path%3D%22url%28%23basketball%29%22%3E%3Cpath%20d%3D%22M-34%200%20H34%20M0%20-34%20V34%20M-24%20-24%20Q13%200%20-24%2024%20M24%20-24%20Q-13%200%2024%2024%22%2F%3E%3C%2Fg%3E%3C%2Fg%3E%3Cg%20transform%3D%22translate%28284%2047%29%20rotate%28-18%29%22%20opacity%3D%22.21%22%3E%3Ccircle%20r%3D%2226%22%2F%3E%3Cg%20clip-path%3D%22url%28%23tennis%29%22%3E%3Cpath%20d%3D%22M-21%20-16%20C4%20-12%204%2012%20-21%2016%20M21%20-16%20C-4%20-12%20-4%2012%2021%2016%22%2F%3E%3C%2Fg%3E%3C%2Fg%3E%3C%2Fg%3E%3C%2Fsvg%3E");background-repeat:no-repeat;background-position:right 12px top 17rem;background-size:clamp(210px,29vw,350px) auto;}
@media (max-width:640px) {.block-container {background-size:185px auto;background-position:right 0 top 20rem;}}
[data-testid="stHeader"] {background:transparent;}
.hero {position:relative;overflow:hidden;border:1px solid #74613a;border-radius:18px;padding:32px 34px;background:linear-gradient(115deg,#172e24 0%,#101e19 55%,#191b14 100%);margin:0 0 24px;}
.hero .suits {position:absolute;right:25px;top:0px;opacity:.18;font-family:Georgia,serif;font-size:100px;color:#c4a56b;letter-spacing:-12px;transform:rotate(-11deg);pointer-events:none;}
.hero .eyebrow,.eyebrow {font-size:11px;font-weight:700;letter-spacing:2.6px;text-transform:uppercase;color:#d8b974;}
.hero h1 {font-family:Georgia,serif;color:#f5e5ba;font-weight:500;font-size:clamp(28px,4vw,47px);margin:.3rem 0 .45rem;line-height:1.15;}
.hero p {color:#bbc7b9;max-width:680px;font-size:15px;margin:0;}
.tile {min-height:136px;border:1px solid #39473d;background:#121d19;border-radius:14px;padding:18px 20px;margin-bottom:12px;}
.tile small {color:#b6bdac;text-transform:uppercase;letter-spacing:1.3px;font-size:10px;}
.tile .value {font-family:Georgia,serif;font-size:29px;color:#e7c67f;line-height:1.2;margin:9px 0;}
.tile p {color:#b6bdac;font-size:12px;margin:0;}
.score {border:1px solid #76633d;background:linear-gradient(150deg,#182c22,#131b17);border-radius:16px;padding:24px;margin:10px 0 16px;}
.score .big {font-family:Georgia,serif;font-size:54px;line-height:1.2;color:#f1d99b;}
.score .rail {height:12px;background:#29382f;border-radius:20px;position:relative;margin:26px 0 9px;}
.score .fill {height:12px;border-radius:20px;background:linear-gradient(90deg,#659687,#d8b974);}
.score .marker {position:absolute;top:-7px;height:26px;width:2px;background:#fff3d0;}
.score .range {display:flex;justify-content:space-between;font-size:11px;color:#b9c0b2;}
.score .class {margin-top:17px;padding:13px;border-left:3px solid #d8b974;background:#1d2c24;color:#efdfb9;font-weight:600;}
[data-testid="stForm"] {border:1px solid #39473d;border-radius:15px;padding:16px;}
[data-testid="stExpander"] {border-color:#3b493d;}
.stButton>button,.stFormSubmitButton>button {border:1px solid #d7b66f!important;background:#d7b66f!important;color:#101710!important;font-weight:700!important;border-radius:9px!important;}
hr {border-color:#344237!important;}
.life {display:flex;align-items:stretch;gap:12px;flex-wrap:wrap;margin:14px 0;} .node {flex:1;min-width:140px;border:1px solid #74613a;background:#172820;border-radius:14px;padding:20px;text-align:center;} .node strong {font-family:Georgia,serif;font-size:24px;color:#e7c67f;} .node p {font-size:12px;color:#bbc7b9;margin:8px 0 0;} .arrow {align-self:center;color:#d8b974;font-size:20px;text-align:center;} .arrow small {display:block;font-size:10px;} .research {border:1px solid #74613a;border-radius:14px;padding:22px;background:linear-gradient(110deg,#172e24,#1e251a);margin:12px 0 20px;} .research h3 {color:#e7c67f;margin:4px 0;} .research p {color:#bbc7b9;margin:8px 0;} .footer {color:#aab5a8;font-size:11px;border-top:1px solid #3c493e;margin-top:32px;padding-top:14px;letter-spacing:.4px;}
.profile-head {display:flex;align-items:center;gap:22px;flex-wrap:wrap;border:1px solid #74613a;border-radius:18px;padding:30px;background:linear-gradient(120deg,#172e24,#121d19);margin:8px 0 22px;}
.profile-initials {width:88px;height:88px;flex:0 0 88px;display:grid;place-items:center;border-radius:50%;border:1px solid #b49a61;background:#202c23;color:#e7c67f;font-family:Georgia,serif;font-size:31px;letter-spacing:1px;}
.profile-head h2 {color:#f5e5ba;font-family:Georgia,serif;font-weight:500;font-size:clamp(24px,3vw,37px);margin:5px 0;}
.profile-head p {color:#bbc7b9;margin:5px 0;font-size:15px;}
/* Monochrome outline icons and a compact editorial navigation. */
.profile-interest {display:flex;align-items:center;gap:12px;border:1px solid #33453a;background:#172820;padding:13px 16px;border-radius:8px;color:#f1eee4;margin:8px 0;font-size:15px;}
.profile-interest .interest-icon {display:block;width:19px;height:19px;flex:0 0 19px;background-color:#d8b974;mask-repeat:no-repeat;mask-position:center;mask-size:contain;-webkit-mask-repeat:no-repeat;-webkit-mask-position:center;-webkit-mask-size:contain;}
.profile-interest .text {line-height:1.3;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button {
    display:flex!important;align-items:center!important;justify-content:flex-start!important;gap:12px!important;
    width:100%!important;min-height:45px!important;padding:9px 12px!important;
    background:transparent!important;border:1px solid transparent!important;border-left:3px solid transparent!important;
    border-radius:6px!important;box-shadow:none!important;color:#e6dfca!important;text-align:left!important;
    font-weight:500!important;
}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button:hover {background:#192920!important;color:#f5e5ba!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button:focus-visible {outline:2px solid #d8b974!important;outline-offset:2px!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button::before {
    content:"";display:block;width:19px;height:19px;flex:0 0 19px;background:#d8b974;
    mask-repeat:no-repeat;mask-position:center;mask-size:contain;-webkit-mask-repeat:no-repeat;-webkit-mask-position:center;-webkit-mask-size:contain;
}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button [data-testid="stMarkdownContainer"] {flex:1;min-width:0;text-align:left;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button p {margin:0!important;text-align:left!important;font-size:14px!important;line-height:1.3!important;font-weight:500!important;color:inherit!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"][class*="_selected"] button {background:#1b2c24!important;border-color:#34483a!important;border-left-color:#d8b974!important;color:#f5e5ba!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"][class*="_selected"] button p {font-weight:650!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"][class*="_selected"] button::after {content:"";width:5px;height:5px;border-radius:50%;background:#d8b974;flex:0 0 5px;}
[data-testid="stSidebar"] [class*="st-key-vipnav_home_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22m3%2010%209-7%209%207v10a1%201%200%200%201-1%201h-5v-7H9v7H4a1%201%200%200%201-1-1z%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22m3%2010%209-7%209%207v10a1%201%200%200%201-1%201h-5v-7H9v7H4a1%201%200%200%201-1-1z%22%2F%3E%3C%2Fsvg%3E");}
[data-testid="stSidebar"] [class*="st-key-vipnav_churn_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%204v16h18M6%208l5%205%204-4%206%207m-5%200h5v-5%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%204v16h18M6%208l5%205%204-4%206%207m-5%200h5v-5%22%2F%3E%3C%2Fsvg%3E");}
[data-testid="stSidebar"] [class*="st-key-vipnav_reactivation_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M20%208a8%208%200%200%200-14-3L3%208m0-5v5h5M4%2016a8%208%200%200%200%2014%203l3-3m0%205v-5h-5%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M20%208a8%208%200%200%200-14-3L3%208m0-5v5h5M4%2016a8%208%200%200%200%2014%203l3-3m0%205v-5h-5%22%2F%3E%3C%2Fsvg%3E");}
[data-testid="stSidebar"] [class*="st-key-vipnav_research_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M9%203h6m-5%200v7l-5.5%208a2%202%200%200%200%201.7%203h11.6a2%202%200%200%200%201.7-3L14%2010V3M8%2015h8%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M9%203h6m-5%200v7l-5.5%208a2%202%200%200%200%201.7%203h11.6a2%202%200%200%200%201.7-3L14%2010V3M8%2015h8%22%2F%3E%3C%2Fsvg%3E");}
[data-testid="stSidebar"] [class*="st-key-vipnav_metrics_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18M7%2017v-5m5%205V8m5%209V5%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18M7%2017v-5m5%205V8m5%209V5%22%2F%3E%3C%2Fsvg%3E");}
[data-testid="stSidebar"] [class*="st-key-vipnav_roadmap_"] button::before {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Ccircle%20cx%3D%225%22%20cy%3D%225%22%20r%3D%222%22%2F%3E%3Ccircle%20cx%3D%2219%22%20cy%3D%2219%22%20r%3D%222%22%2F%3E%3Cpath%20d%3D%22M7%205h8a4%204%200%200%201%200%208H9a3%203%200%200%200%200%206h8%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Ccircle%20cx%3D%225%22%20cy%3D%225%22%20r%3D%222%22%2F%3E%3Ccircle%20cx%3D%2219%22%20cy%3D%2219%22%20r%3D%222%22%2F%3E%3Cpath%20d%3D%22M7%205h8a4%204%200%200%201%200%208H9a3%203%200%200%200%200%206h8%22%2F%3E%3C%2Fsvg%3E");}
.profile-interest .interest-macro {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%2020h18M5%2016v-4m5%204V9m5%207v-6m5%206V4M3%2010l6-6%205%202%206-4m-4%200h4v4%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%2020h18M5%2016v-4m5%204V9m5%207v-6m5%206V4M3%2010l6-6%205%202%206-4m-4%200h4v4%22%2F%3E%3C%2Fsvg%3E");}
.profile-interest .interest-econometrics {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18m-15-4L19%205%22%2F%3E%3Ccircle%20cx%3D%228%22%20cy%3D%2212%22%20r%3D%221%22%2F%3E%3Ccircle%20cx%3D%2213%22%20cy%3D%2215%22%20r%3D%221%22%2F%3E%3Ccircle%20cx%3D%2217%22%20cy%3D%228%22%20r%3D%221%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18m-15-4L19%205%22%2F%3E%3Ccircle%20cx%3D%228%22%20cy%3D%2212%22%20r%3D%221%22%2F%3E%3Ccircle%20cx%3D%2213%22%20cy%3D%2215%22%20r%3D%221%22%2F%3E%3Ccircle%20cx%3D%2217%22%20cy%3D%228%22%20r%3D%221%22%2F%3E%3C%2Fsvg%3E");}
.profile-interest .interest-market {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%205h18v14H3zM6%2014l4-4%204%203%204-5%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%205h18v14H3zM6%2014l4-4%204%203%204-5%22%2F%3E%3C%2Fsvg%3E");}
.profile-interest .interest-statistics {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M4%2020h16M5%2020V10h3v10m2%200V4h4v16m2%200v-7h3v7%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M4%2020h16M5%2020V10h3v10m2%200V4h4v16m2%200v-7h3v7%22%2F%3E%3C%2Fsvg%3E");}
/* Team navigation: native buttons, styled as compact professional profile cards. */
.st-key-team_footer .stButton>button {background:transparent!important;border:0!important;color:#e7c67f!important;box-shadow:none!important;text-decoration:underline;text-underline-offset:4px;padding:0!important;min-height:30px;justify-content:flex-start!important;font-weight:600!important;}
.st-key-team_footer .stButton>button:hover {color:#fff3d0!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button,
[data-testid="stSidebar"] .st-key-team_card_julian button {
    display:flex!important;align-items:center!important;justify-content:flex-start!important;gap:10px!important;
    background:transparent!important;border:1px solid transparent!important;border-radius:11px!important;
    padding:10px 8px!important;min-height:66px!important;width:100%!important;
    color:#f5e5ba!important;text-align:left!important;box-shadow:none!important;
}
[data-testid="stSidebar"] .st-key-team_card_daniel button:hover,
[data-testid="stSidebar"] .st-key-team_card_julian button:hover {background:#172820!important;border-color:#74613a!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button:focus-visible,
[data-testid="stSidebar"] .st-key-team_card_julian button:focus-visible {outline:2px solid #d8b974!important;outline-offset:2px!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button::before,
[data-testid="stSidebar"] .st-key-team_card_julian button::before {
    display:grid;place-items:center;width:40px;height:40px;flex:0 0 40px;border-radius:50%;
    border:1px solid #74613a;background:#26382b;color:#e7c67f;font-size:13px;font-weight:600;
}
[data-testid="stSidebar"] .st-key-team_card_daniel button::before {content:"DH";}
[data-testid="stSidebar"] .st-key-team_card_julian button::before {content:"JV";}
[data-testid="stSidebar"] .st-key-team_card_daniel button::after,
[data-testid="stSidebar"] .st-key-team_card_julian button::after {content:"›";color:#d8b974;font-size:22px;line-height:1;margin-left:auto;flex:0 0 12px;}
[data-testid="stSidebar"] .st-key-team_card_daniel button [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] .st-key-team_card_julian button [data-testid="stMarkdownContainer"] {flex:1;min-width:0;text-align:left;}
[data-testid="stSidebar"] .st-key-team_card_daniel button p,
[data-testid="stSidebar"] .st-key-team_card_julian button p {margin:0!important;text-align:left!important;font-size:14px!important;font-weight:600!important;line-height:1.35!important;color:#f5e5ba!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button p::after,
[data-testid="stSidebar"] .st-key-team_card_julian button p::after {display:block;color:#aab5a8;font-size:12px;font-weight:400;margin-top:3px;}
[data-testid="stSidebar"] .st-key-team_card_daniel button p::after {content:"Economista";}
[data-testid="stSidebar"] .st-key-team_card_julian button p::after {content:"Estadístico";}

/* Compact sidebar: let Streamlit manage the layout and its natural element heights.
   Do not override stVerticalBlock gap, flex-shrink, or markdown overflow. */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0.85rem!important;padding-bottom:0.6rem!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button {min-height:36px!important;padding:5px 8px!important;gap:10px!important;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button::before {width:17px;height:17px;flex:0 0 17px;}
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button p {font-size:13px!important;line-height:1.35!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button,
[data-testid="stSidebar"] .st-key-team_card_julian button {min-height:47px!important;padding:5px 7px!important;gap:9px!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button::before,
[data-testid="stSidebar"] .st-key-team_card_julian button::before {width:32px;height:32px;flex:0 0 32px;font-size:11px;}
[data-testid="stSidebar"] .st-key-team_card_daniel button p,
[data-testid="stSidebar"] .st-key-team_card_julian button p {font-size:13px!important;line-height:1.35!important;}
[data-testid="stSidebar"] .st-key-team_card_daniel button p::after,
[data-testid="stSidebar"] .st-key-team_card_julian button p::after {font-size:11px;margin-top:2px;line-height:1.3;}
[data-testid="stSidebar"] .st-key-sidebar_brand p {font-size:14px;line-height:1.45;color:#f5e5ba;}
[data-testid="stSidebar"] .st-key-sidebar_brand [data-testid="stCaptionContainer"] p {font-size:10px;line-height:1.4;color:#a49f86;}
/* Reserve actual layout height for each heading, not padding on a Markdown paragraph.
   The label and the first button remain separate elements in normal document flow. */
[data-testid="stSidebar"] .st-key-sidebar_nav_title,
[data-testid="stSidebar"] .st-key-sidebar_team_title {
    box-sizing:border-box!important;min-height:30px!important;flex-shrink:0!important;
    overflow:visible!important;margin:0!important;padding:0!important;
}
[data-testid="stSidebar"] .sidebar-section-label {
    display:block;box-sizing:border-box;min-height:30px;
    padding:7px 4px 8px;margin:0;line-height:15px;
    font-size:11px;font-weight:600;color:#a49f86;letter-spacing:.7px;
    white-space:normal;
}
[data-testid="stSidebar"] .st-key-sidebar_nav_title .sidebar-section-label {min-height:34px;padding-top:9px;padding-bottom:10px;}
[data-testid="stSidebar"] .st-key-sidebar_nav_title {min-height:34px!important;}
/* Allow wrapped menu titles to grow on narrower sidebars. */
[data-testid="stSidebar"] [class*="st-key-vipnav_"] button {height:auto!important;}

[data-testid="stSidebar"] .st-key-sidebar_notes [data-testid="stCaptionContainer"] p {font-size:11px;line-height:1.45;color:#aab5a8;}
/* Native layout containers own all spacing; small screens retain scrolling if needed. */
.profile-interest .interest-time-series {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18M6%2015l4-5%204%203%206-7%22%2F%3E%3Ccircle%20cx%3D%2220%22%20cy%3D%226%22%20r%3D%221%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M3%203v18h18M6%2015l4-5%204%203%206-7%22%2F%3E%3Ccircle%20cx%3D%2220%22%20cy%3D%226%22%20r%3D%221%22%2F%3E%3C%2Fsvg%3E");}
.profile-interest .interest-computing {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Crect%20x%3D%223%22%20y%3D%224%22%20width%3D%2218%22%20height%3D%2213%22%20rx%3D%222%22%2F%3E%3Cpath%20d%3D%22M8%2021h8m-4-4v4m-3-13-3%203%203%203m6-6%203%203-3%203%22%2F%3E%3C%2Fsvg%3E");-webkit-mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22black%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Crect%20x%3D%223%22%20y%3D%224%22%20width%3D%2218%22%20height%3D%2213%22%20rx%3D%222%22%2F%3E%3Cpath%20d%3D%22M8%2021h8m-4-4v4m-3-13-3%203%203%203m6-6%203%203-3%203%22%2F%3E%3C%2Fsvg%3E");}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def bundle_for(kind): return load_bundle(kind)

def tile(label,value,note):
    st.markdown(f'<div class="tile"><small>{html.escape(label)}</small><div class="value">{html.escape(str(value))}</div><p>{html.escape(note)}</p></div>',unsafe_allow_html=True)

def hero(section):
    st.markdown(f'''<div class="hero"><div class="suits">♠ ♥ ♣ ♦</div><div class="eyebrow">IGAMING · PREDICTIVE ANALYTICS</div><h1>VIP Intelligence</h1><p>{html.escape(section)} · Modelos predictivos para el estudio de transiciones del segmento VIP en iGaming.</p></div>''',unsafe_allow_html=True)

# Professional profile pages are separate from the analytical navigation.
TEAM_PROFILES = {
    'daniel': {
        'name': 'Edwin Daniel Holguín Ángel', 'short': 'Daniel Holguín', 'initials': 'DH',
        'profession': 'Economista', 'university': 'Universidad de Antioquia',
        'interests': ['Macroeconomía', 'Econometría', 'Análisis de mercado'],
        'bio': 'Economista de la Universidad de Antioquia, con interés en la macroeconomía, la econometría y el análisis de mercados, así como en la aplicación de métodos cuantitativos al estudio de fenómenos económicos.',
        'role': 'Co-desarrollador de VIP Intelligence'
    },
    'julian': {
        'name': 'Julián Vega Castellón', 'short': 'Julián Vega', 'initials': 'JV',
        'profession': 'Estadístico', 'university': 'Universidad de Antioquia',
        'interests': ['Estadística aplicada', 'Series de tiempo', 'Ciencias de la computación'],
        'bio': 'Estadístico de la Universidad de Antioquia, con interés en la estadística aplicada, el análisis de series de tiempo y las ciencias de la computación, orientado al estudio de datos mediante métodos cuantitativos y computacionales.',
        'role': 'Co-desarrollador de VIP Intelligence'
    }
}

INTEREST_ICONS = {
    'Macroeconomía': 'macro',
    'Econometría': 'econometrics',
    'Análisis de mercado': 'market',
    'Estadística aplicada': 'statistics',
    'Series de tiempo': 'time-series',
    'Ciencias de la computación': 'computing',
}

NAV_ITEMS = [
    ('Inicio · Ciclo de vida', 'home'),
    ('Churn VIP Intelligence', 'churn'),
    ('Reactivation VIP Intelligence', 'reactivation'),
    ('Research Lab · Ciclo VIP', 'research'),
    ('Evaluación y metodología', 'metrics'),
    ('Development Roadmap', 'roadmap'),
]

# Widget callbacks execute before Streamlit redraws the page. A single navigation
# state determines both the content and the selected menu item on every run.
def open_team_profile(person):
    st.session_state['team_profile_active'] = person


def close_team_profile():
    st.session_state.pop('team_profile_active', None)


def select_main_page(label):
    st.session_state['vip_main_navigation'] = label
    close_team_profile()


if st.session_state.get('vip_main_navigation') not in dict(NAV_ITEMS):
    st.session_state['vip_main_navigation'] = NAV_ITEMS[0][0]

section = st.session_state['vip_main_navigation']
active_person = st.session_state.get('team_profile_active')
if active_person in TEAM_PROFILES:
    st.markdown(f'''<style>[data-testid="stSidebar"] .st-key-team_card_{active_person} button {{background:#1b2c24!important;border-color:#74613a!important;}}</style>''', unsafe_allow_html=True)

# Use Streamlit's own container layout rather than CSS overrides of its internal gaps.
# Older Streamlit versions fall back to their default spacing.
def sidebar_group(key, gap=None):
    import inspect
    if 'gap' in inspect.signature(st.container).parameters:
        return st.container(key=key, gap=gap)
    return st.container(key=key)

with st.sidebar:
    with sidebar_group('sidebar_brand', None):
        st.markdown('**♠ VIP INTELLIGENCE**')
        st.caption('MACHINE LEARNING / VIP LIFECYCLE')
    with sidebar_group('sidebar_navigation', None):
        with sidebar_group('sidebar_nav_title', None):
            st.markdown('<div class="sidebar-section-label">NAVEGACIÓN</div>', unsafe_allow_html=True)
        for label, nav_key in NAV_ITEMS:
            selected = label == section and active_person not in TEAM_PROFILES
            with sidebar_group(f'vipnav_{nav_key}_{"selected" if selected else "idle"}', None):
                st.button(label, key=f'vipnav_button_{nav_key}', use_container_width=True,
                          on_click=select_main_page, args=(label,))
    with sidebar_group('sidebar_team', None):
        with sidebar_group('sidebar_team_title', None):
            st.markdown('<div class="sidebar-section-label">EQUIPO DE DESARROLLO</div>', unsafe_allow_html=True)
        for person in ('daniel', 'julian'):
            member = TEAM_PROFILES[person]
            with sidebar_group(f'team_card_{person}', None):
                st.button(member['short'], key=f'team_sidebar_{person}', on_click=open_team_profile,
                          args=(person,), use_container_width=True,
                          help=f"{member['profession']} · Ver perfil profesional")
    with sidebar_group('sidebar_notes', None):
        st.caption('Economía · Estadística · Ciencia de Datos')
        st.caption('Demo con perfiles ficticios. No ingresar datos personales ni confidenciales.')

if active_person in TEAM_PROFILES:
    hero('Equipo de desarrollo · Perfil profesional')
else:
    hero(section)

# Presentation groups; all variables required by the serialized estimators are present.
GROUPS={
'churn': [('Perfil VIP y contexto',['nivel_vip','antiguedad_meses','venia_prev','cambio_nivel','mes_mundial','perfilado']),('Actividad del mes',['dias_activos_mes','recencia_fin_mes','tickets_mes','spins_mes','apuesta_dep_mes','apuesta_casino_mes']),('Valor económico y bonos',['deposito_mes','retiro_mes','ggr_dep_mes','ggr_slot_mes','ggr_live_mes','ggr_virt_mes','bono_total_mes','usa_bono_mes']),('Cambios frente al mes anterior',['delta_dias_activos','delta_deposito','delta_ggr'])],
'reactivacion':[('Historial y ausencia VIP',['meses_fuera_vip','ultimo_nivel_vip','nivel_vip_max_historico','meses_vip_historicos','racha_vip_previa','reactivaciones_previas','cambio_nivel_ultimo_mes']),('Actividad del último mes VIP',['dias_activos_ultimo_mes','recencia_fin_ultimo_mes','tickets_ultimo_mes','spins_ultimo_mes','apuesta_total_ultimo_mes']),('Valor económico del último mes VIP',['deposito_ultimo_mes','retiro_ultimo_mes','ggr_general_ultimo_mes','bono_total_ultimo_mes']),('Historial agregado',['deposito_promedio_historico','ggr_promedio_historico','apuesta_promedio_historico','bono_promedio_historico','dias_activos_promedio_historico']),('Cambios antes de la salida',['delta_dias_activos_ultimo_mes','delta_deposito_ultimo_mes','delta_ggr_ultimo_mes'])]}
LABELS = {
    'nivel_vip': 'Nivel VIP',
    'antiguedad_meses': 'Antigüedad VIP (meses)',
    'venia_prev': '¿Era VIP el mes anterior?',
    'cambio_nivel': 'Cambio de nivel VIP',
    'mes_mundial': '¿Mes del Mundial (junio/julio de 2026)?',
    'perfilado': 'Perfil histórico de producto',
    'dias_activos_mes': 'Días activos del mes',
    'recencia_fin_mes': 'Días desde la última actividad al cierre',
    'tickets_mes': 'Tickets del mes',
    'spins_mes': 'Spins del mes',
    'apuesta_dep_mes': 'Apuestas deportivas del mes',
    'apuesta_casino_mes': 'Apuestas de casino del mes',
    'deposito_mes': 'Depósitos del mes',
    'retiro_mes': 'Retiros del mes',
    'ggr_dep_mes': 'GGR deportivas',
    'ggr_slot_mes': 'GGR slots',
    'ggr_live_mes': 'GGR casino en vivo',
    'ggr_virt_mes': 'GGR virtuales',
    'bono_total_mes': 'Bonos del mes',
    'usa_bono_mes': '¿Usó bonos en el mes?',
    'delta_dias_activos': 'Variación de días activos',
    'delta_deposito': 'Variación de depósitos',
    'delta_ggr': 'Variación de GGR',
    'meses_fuera_vip': 'Meses fuera del segmento VIP',
    'ultimo_nivel_vip': 'Último nivel VIP',
    'nivel_vip_max_historico': 'Nivel VIP máximo observado',
    'meses_vip_historicos': 'Meses observados como VIP',
    'racha_vip_previa': 'Racha VIP consecutiva previa',
    'reactivaciones_previas': 'Reingresos VIP previos',
    'cambio_nivel_ultimo_mes': 'Cambio de nivel en el último mes VIP',
    'dias_activos_ultimo_mes': 'Días activos del último mes VIP',
    'recencia_fin_ultimo_mes': 'Recencia al cierre del último mes VIP',
    'tickets_ultimo_mes': 'Tickets del último mes VIP',
    'spins_ultimo_mes': 'Spins del último mes VIP',
    'apuesta_total_ultimo_mes': 'Apuestas del último mes VIP',
    'deposito_ultimo_mes': 'Depósitos del último mes VIP',
    'retiro_ultimo_mes': 'Retiros del último mes VIP',
    'ggr_general_ultimo_mes': 'GGR del último mes VIP',
    'bono_total_ultimo_mes': 'Bonos del último mes VIP',
    'deposito_promedio_historico': 'Promedio histórico de depósitos',
    'ggr_promedio_historico': 'Promedio histórico de GGR',
    'apuesta_promedio_historico': 'Promedio histórico de apuestas',
    'bono_promedio_historico': 'Promedio histórico de bonos',
    'dias_activos_promedio_historico': 'Promedio histórico de días activos',
    'delta_dias_activos_ultimo_mes': 'Variación previa de días activos',
    'delta_deposito_ultimo_mes': 'Variación previa de depósitos',
    'delta_ggr_ultimo_mes': 'Variación previa de GGR',
}

# Display order and captions only; inference retains the original category values.
VIP_FIELDS = {'nivel_vip', 'ultimo_nivel_vip', 'nivel_vip_max_historico'}
VIP_ORDER = ('bronce', 'plata', 'oro', 'diamante')
CATEGORY_LABELS = {
    'bronce': '🥉 Bronce', 'plata': '🥈 Plata', 'oro': '🥇 Oro', 'diamante': '💎 Diamante',
    'si': 'Sí', 'no': 'No', 'ascendio': 'Ascendió', 'descendio': 'Descendió',
    'se_mantuvo': 'Se mantuvo', 'no_aplica': 'No aplica',
}

def display_category(value):
    return CATEGORY_LABELS.get(value, str(value))

def display_options(name, categories):
    options = list(categories)
    if name in VIP_FIELDS:
        # Preserve the estimator's available categories, even if new ones appear.
        return [v for v in VIP_ORDER if v in options] + [v for v in options if v not in VIP_ORDER]
    return options

COUNTS={'antiguedad_meses','dias_activos_mes','recencia_fin_mes','tickets_mes','spins_mes','delta_dias_activos','meses_fuera_vip','meses_vip_historicos','racha_vip_previa','reactivaciones_previas','dias_activos_ultimo_mes','recencia_fin_ultimo_mes','tickets_ultimo_mes','spins_ultimo_mes','delta_dias_activos_ultimo_mes'}

def field(kind,name,bundle,revision,defaults=None):
    d=(DEFAULTS[kind] if defaults is None else defaults)[name]; key=f'{kind}_{revision}_{name}'; label=LABELS.get(name,name.replace('_',' ').capitalize()); cats=get_categories(kind,bundle)
    if name in cats:
        opts = display_options(name, cats[name])
        return st.selectbox(label, opts, index=opts.index(d), key=key, format_func=display_category)
    if name in COUNTS:
        low=-31 if name.startswith('delta_') else (1 if name in {'antiguedad_meses','meses_fuera_vip','meses_vip_historicos','racha_vip_previa','dias_activos_mes','dias_activos_ultimo_mes'} else 0)
        upper=31 if 'dias_activos' in name or 'recencia' in name else (9 if name in {'antiguedad_meses','meses_vip_historicos','racha_vip_previa','reactivaciones_previas'} else (7 if name=='meses_fuera_vip' else None))
        return st.number_input(label,min_value=low,max_value=upper,value=int(d),step=1,key=key)
    low=None if name.startswith(('ggr_','delta_')) else 0.
    upper=31. if name=='dias_activos_promedio_historico' else None
    return st.number_input(label,min_value=low,max_value=upper,value=float(d),step=1.,format='%.2f',key=key)

def probability_label(kind):
    return 'Probabilidad estimada de churn VIP' if kind=='churn' else 'Probabilidad estimada de reactivación VIP'

def event_description(kind):
    return ('Perder la calificación VIP en el mes siguiente (M+1), no abandonar la plataforma.' if kind=='churn' else 'Volver a calificar como VIP en el mes siguiente (M+1), no necesariamente volver a jugar.')

def score_panel(kind,result):
    if result['fuera_demo']:
        fields = ', '.join(LABELS[f] for f in result['fuera_demo'])
        st.warning('Fuera de los intervalos conservadores de demostración: ' + fields + '. El resultado es exploratorio; puede quedar fuera del soporte observado. No se ha validado su fiabilidad.')
    else:
        st.caption('Entradas dentro de los intervalos de demostración y coherentes con las reglas comprobadas. Esto no garantiza soporte conjunto ni validez estadística.')
    s=result['score']*100; u=result['umbral']*100
    positive='Clase 1 · Pérdida de calificación VIP' if kind=='churn' else 'Clase 1 · Reingreso al segmento VIP'
    negative='Clase 0 · No se anticipa pérdida de calificación' if kind=='churn' else 'Clase 0 · No se anticipa reingreso'
    label=positive if result['clase'] else negative
    st.markdown(f'''<div class="score"><div class="eyebrow">{html.escape(probability_label(kind))}</div><div class="big">{s:.2f}%</div><div class="rail"><div class="fill" style="width:{s:.6f}%"></div><div class="marker" style="left:{u:.6f}%"></div></div><div class="range"><span>0%</span><span>Umbral {u:.2f}%</span><span>100%</span></div><div class="class">{html.escape(label)}</div></div>''',unsafe_allow_html=True)
    st.write('**Evento estimado:** '+event_description(kind))
    st.caption('Estimación del modelo sin calibración demostrada; no equivale a una frecuencia real comprobada. La línea indica el umbral de clasificación, no un límite de certeza.')
    st.info('Resultado para un caso hipotético. No autoriza decisiones automatizadas sobre personas. En una aplicación real se requerirían validación adicional, consentimiento, controles de juego responsable y exclusiones pertinentes.')
    with st.expander('Ver entrada que recibió el modelo'):
        st.dataframe(result['entrada'],hide_index=True)

def reset_synthetic_example(kind):
    # A new form and widget identity discards even unsubmitted browser edits.
    revision_key = f'form_revision_{kind}'
    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1
    st.session_state.pop(f'manual_defaults_{kind}', None)
    st.session_state.pop(f'result_{kind}', None)
    st.session_state[f'reset_notice_{kind}'] = True

# Complete fictional scenarios, not sampled from the source dataset.
# Names describe inputs, not a promised or optimized outcome.
def synthetic_profiles(kind):
    d=DEFAULTS[kind]
    if kind=='churn':
        return {
            'A · Actividad sostenida': ( 'Perfil con actividad frecuente y variaciones moderadas.', dict(d,
                nivel_vip='oro', antiguedad_meses=6, dias_activos_mes=25, recencia_fin_mes=1,
                tickets_mes=160, spins_mes=800, apuesta_dep_mes=16000., apuesta_casino_mes=14000.,
                deposito_mes=5500., retiro_mes=2000., ggr_dep_mes=420., ggr_slot_mes=300.,
                ggr_live_mes=0., ggr_virt_mes=0., bono_total_mes=120., delta_dias_activos=2,
                delta_deposito=400., delta_ggr=80., cambio_nivel='se_mantuvo')),
            'B · Actividad intermedia': ('Perfil con menor frecuencia y descenso moderado de actividad.', dict(d)),
            'C · Actividad decreciente': ('Perfil con menor actividad reciente y disminución del valor histórico.', dict(d,
                nivel_vip='bronce', antiguedad_meses=4, dias_activos_mes=6, recencia_fin_mes=18,
                tickets_mes=20, spins_mes=90, apuesta_dep_mes=2600., apuesta_casino_mes=1800.,
                deposito_mes=5000., retiro_mes=400., ggr_dep_mes=60., ggr_slot_mes=40.,
                ggr_live_mes=0., ggr_virt_mes=0., bono_total_mes=20., delta_dias_activos=-12,
                delta_deposito=-1800., delta_ggr=-320., cambio_nivel='descendio')),
            'D · VIP reciente': ('Perfil ficticio con dos meses VIP, actividad frecuente y ascenso de nivel.', dict(d,
                nivel_vip='plata', antiguedad_meses=2, dias_activos_mes=20, recencia_fin_mes=3,
                tickets_mes=110, spins_mes=400, apuesta_dep_mes=9000., apuesta_casino_mes=11000.,
                deposito_mes=5500., retiro_mes=950., ggr_dep_mes=220., ggr_slot_mes=210.,
                ggr_live_mes=0., ggr_virt_mes=0., bono_total_mes=80., delta_dias_activos=4,
                delta_deposito=600., delta_ggr=90., cambio_nivel='ascendio')),
            'E · Historial estable': ('Perfil ficticio con nivel oro y un historial de cinco meses, con actividad regular.', dict(d,
                nivel_vip='oro', antiguedad_meses=5, dias_activos_mes=16, recencia_fin_mes=6,
                tickets_mes=70, spins_mes=350, apuesta_dep_mes=9500., apuesta_casino_mes=10000.,
                deposito_mes=5500., retiro_mes=1000., ggr_dep_mes=190., ggr_slot_mes=160.,
                ggr_live_mes=0., ggr_virt_mes=0., bono_total_mes=70., delta_dias_activos=0,
                delta_deposito=0., delta_ggr=0., cambio_nivel='se_mantuvo')),
        }
    return {
        'A · Ausencia prolongada': ('Dos meses VIP consecutivos observados antes de una ausencia de cuatro meses.', dict(d,
            meses_fuera_vip=4, ultimo_nivel_vip='bronce', nivel_vip_max_historico='plata',
            meses_vip_historicos=2, racha_vip_previa=2, reactivaciones_previas=0,
            dias_activos_ultimo_mes=7, recencia_fin_ultimo_mes=15, tickets_ultimo_mes=20,
            spins_ultimo_mes=100, apuesta_total_ultimo_mes=5000., deposito_ultimo_mes=5500.,
            retiro_ultimo_mes=350., ggr_general_ultimo_mes=100., bono_total_ultimo_mes=20.,
            cambio_nivel_ultimo_mes='descendio', delta_dias_activos_ultimo_mes=-10,
            delta_deposito_ultimo_mes=-1500., delta_ggr_ultimo_mes=-240.,
            deposito_promedio_historico=6250., ggr_promedio_historico=220.,
            apuesta_promedio_historico=8100., bono_promedio_historico=60., dias_activos_promedio_historico=12.)),
        'B · Historial continuo': ('Tres meses VIP consecutivos, con actividad histórica regular y ausencia de dos meses.', dict(d,
            meses_fuera_vip=2, ultimo_nivel_vip='plata', nivel_vip_max_historico='plata',
            meses_vip_historicos=3, racha_vip_previa=3, reactivaciones_previas=0,
            dias_activos_ultimo_mes=18, recencia_fin_ultimo_mes=5, tickets_ultimo_mes=90,
            spins_ultimo_mes=250, apuesta_total_ultimo_mes=20000., deposito_ultimo_mes=6000.,
            retiro_ultimo_mes=1200., ggr_general_ultimo_mes=400., bono_total_ultimo_mes=100.,
            cambio_nivel_ultimo_mes='se_mantuvo', delta_dias_activos_ultimo_mes=-3,
            delta_deposito_ultimo_mes=-500., delta_ggr_ultimo_mes=-120.,
            deposito_promedio_historico=6700., ggr_promedio_historico=520.,
            apuesta_promedio_historico=24000., bono_promedio_historico=130., dias_activos_promedio_historico=21.)),
        'C · Reingreso previo': ('Cuatro meses VIP observados, un reingreso previo y una ausencia reciente.', dict(d,
            meses_fuera_vip=1, ultimo_nivel_vip='plata', nivel_vip_max_historico='plata',
            meses_vip_historicos=4, racha_vip_previa=2, reactivaciones_previas=1,
            cambio_nivel_ultimo_mes='se_mantuvo')),
        'D · Ausencia reciente': ('Tres meses VIP consecutivos y un mes fuera del segmento, con actividad histórica moderada.', dict(d,
            meses_fuera_vip=1, ultimo_nivel_vip='bronce', nivel_vip_max_historico='bronce',
            meses_vip_historicos=3, racha_vip_previa=3, reactivaciones_previas=0,
            dias_activos_ultimo_mes=12, recencia_fin_ultimo_mes=8, tickets_ultimo_mes=55,
            spins_ultimo_mes=180, apuesta_total_ultimo_mes=9000., deposito_ultimo_mes=5500.,
            retiro_ultimo_mes=650., ggr_general_ultimo_mes=200., bono_total_ultimo_mes=50.,
            cambio_nivel_ultimo_mes='se_mantuvo', delta_dias_activos_ultimo_mes=-2,
            delta_deposito_ultimo_mes=-200., delta_ggr_ultimo_mes=-50.,
            deposito_promedio_historico=5700., ggr_promedio_historico=250.,
            apuesta_promedio_historico=10500., bono_promedio_historico=60., dias_activos_promedio_historico=14.)),
        'E · Histórico de nivel oro': ('Cuatro meses VIP, un reingreso anterior y dos meses de ausencia.', dict(d,
            meses_fuera_vip=2, ultimo_nivel_vip='oro', nivel_vip_max_historico='oro',
            meses_vip_historicos=4, racha_vip_previa=2, reactivaciones_previas=1,
            dias_activos_ultimo_mes=20, recencia_fin_ultimo_mes=4, tickets_ultimo_mes=100,
            spins_ultimo_mes=500, apuesta_total_ultimo_mes=26000., deposito_ultimo_mes=5500.,
            retiro_ultimo_mes=1600., ggr_general_ultimo_mes=550., bono_total_ultimo_mes=120.,
            cambio_nivel_ultimo_mes='se_mantuvo', delta_dias_activos_ultimo_mes=1,
            delta_deposito_ultimo_mes=200., delta_ggr_ultimo_mes=50.,
            deposito_promedio_historico=5300., ggr_promedio_historico=500.,
            apuesta_promedio_historico=24000., bono_promedio_historico=110., dias_activos_promedio_historico=19.)),
    }

def load_manual_profile(kind,profile):
    st.session_state[f'manual_defaults_{kind}']=dict(profile)
    revision_key=f'form_revision_{kind}'
    st.session_state[revision_key]=st.session_state.get(revision_key,0)+1
    st.session_state.pop(f'result_{kind}',None)
    st.session_state[f'mode_{kind}']='Predicción manual'
    st.session_state[f'profile_notice_{kind}']=True

def profile_table(kind,bundle,profiles):
    cats=get_categories(kind,bundle)
    rows=[]
    for group,fields in GROUPS[kind]:
        for f in fields:
            row={'Grupo':group,'Variable':LABELS.get(f,f)}
            for name,values in profiles.items():
                v=values[f]
                row[name]=display_category(v) if f in cats else ('No aplica' if pd.isna(v) else str(v))
            rows.append(row)
    return pd.DataFrame(rows)

# Five controls informed by permutation importance in the original notebooks.
QUICK_FIELDS = {
    'churn': ('antiguedad_meses','recencia_fin_mes','deposito_mes','ggr_dep_mes','retiro_mes'),
    'reactivacion': ('meses_vip_historicos','apuesta_promedio_historico','meses_fuera_vip','ggr_promedio_historico','deposito_ultimo_mes'),
}

def _quick_ranges(kind,base,history=None):
    def money(v,minimum=0.):
        return sorted(set([float(v)]+[round(max(minimum,v*f),2) for f in (.5,.75,1.,1.25,1.5)]))
    if kind=='churn':
        return {
            'antiguedad_meses': list(range(2 if base['venia_prev']=='si' else 1,10)),
            'recencia_fin_mes': _sensitivity_ranges(kind,base)['recencia_fin_mes'],
            'deposito_mes': money(base['deposito_mes'],max(0.,base['delta_deposito'])),
            'ggr_dep_mes': [base['ggr_dep_mes']+d for d in (-200.,-100.,0.,100.,200.)],
            'retiro_mes': money(base['retiro_mes']),
        }
    n0=base['meses_vip_historicos']; r=base['reactivaciones_previas']
    n=n0 if history is None else int(history)
    nmax=max(n0,8-base['meses_fuera_vip']-r)
    v=base['ggr_promedio_historico']
    return {
        'meses_vip_historicos': list(range(n0,nmax+1)),
        'apuesta_promedio_historico': money(base['apuesta_promedio_historico'],base['apuesta_total_ultimo_mes']/n),
        'meses_fuera_vip': list(range(1,min(5,8-n-r)+1)),
        'ggr_promedio_historico': [v+d for d in (-200.,-100.,0.,100.,200.)],
        'deposito_ultimo_mes': money(base['deposito_ultimo_mes']),
    }

def quick_ranges(kind,base,history=None):
    ranges = _quick_ranges(kind,base,history)
    return {f: [v for v in values if DEMO_RANGES[kind][f][0] <= v <= DEMO_RANGES[kind][f][1]]
            for f, values in ranges.items()}


def complete_quick_profile(kind,base,edited):
    result=dict(base,**edited)
    if kind=='reactivacion':
        n=int(result['meses_vip_historicos'])
        if base['reactivaciones_previas']==0:
            result['racha_vip_previa']=n
        # Keep previous month's deposit fixed; additional historical months use baseline average.
        difference=result['deposito_ultimo_mes']-base['deposito_ultimo_mes']
        result['delta_deposito_ultimo_mes']=base['delta_deposito_ultimo_mes']+difference
        result['deposito_promedio_historico']=base['deposito_promedio_historico']+difference/n
        # Two VIP months: average and last GGR determine the previous GGR.
        if n==2 and result['ggr_promedio_historico']!=base['ggr_promedio_historico']:
            result['delta_ggr_ultimo_mes']=2*(base['ggr_general_ultimo_mes']-result['ggr_promedio_historico'])
    return result


def reset_quick_profile(kind):
    key=f'quick_revision_{kind}'
    st.session_state[key]=st.session_state.get(key,0)+1


def profiles_page(kind,bundle):
    st.subheader('Explora cinco perfiles sintéticos')
    st.markdown('**'+probability_label(kind)+'**')
    st.caption(event_description(kind)+' Todas las estimaciones carecen de calibración demostrada.')
    st.write('Empieza con un ejemplo completo y ficticio. Puedes cambiar algunos atributos principales sin completar todo el formulario. Todos los atributos participan en el cálculo. En reactivación, determinados atributos vinculados se ajustan para mantener la coherencia del historial.')
    profiles=synthetic_profiles(kind)
    results={name:predict(kind,bundle,values) for name,(_,values) in profiles.items()}
    items=list(profiles.items())
    for offset in (0,3):
        for col,(name,(description,values)) in zip(st.columns(3 if offset==0 else 2),items[offset:offset+3]):
            with col:
                r=results[name]
                tile(name,f"{r['score']:.2%}",description)
                st.caption(f"Clase {r['clase']} · umbral {r['umbral']:.2%}")
    st.divider()
    st.subheader('Personalización rápida')
    name=st.selectbox('Selecciona un perfil ficticio',list(profiles),key=f'profile_detail_{kind}')
    description,base=profiles[name]
    st.caption(description)
    st.button('Restablecer parámetros del perfil',key=f'reset_quick_{kind}',on_click=reset_quick_profile,args=(kind,))
    revision=st.session_state.get(f'quick_revision_{kind}',0)
    st.caption('Cinco atributos destacados por importancia por permutación e interpretabilidad. La evidencia procede de las evaluaciones de los notebooks; no representa efectos causales.')
    edited={}
    ranges=quick_ranges(kind,base)
    def choose(f,options,dependent_key=''):
        options=sorted(set(options))
        if not options:
            options=[base[f]]
        return st.selectbox(LABELS[f],options,index=options.index(base[f]) if base[f] in options else 0,
            key=f'quick_{kind}_{revision}_{name}_{f}_{dependent_key}',format_func=lambda v:f'{v:g}')
    fields=QUICK_FIELDS[kind]
    for col,f in zip(st.columns(3),fields[:3]):
        with col:
            if kind=='reactivacion' and f!='meses_vip_historicos':
                n=edited['meses_vip_historicos']
                ranges=quick_ranges(kind,base,n)
                edited[f]=choose(f,ranges[f],str(n))
            else:
                edited[f]=choose(f,ranges[f])
    for col,f in zip(st.columns(2),fields[3:]):
        with col:
            edited[f]=choose(f,ranges[f])
    edited=complete_quick_profile(kind,base,edited)
    st.caption(f'Controles principales: 5 de {len(bundle["features"])}. Para editar todos los atributos, usa Predicción manual. Los valores disponibles son escenarios ficticios acotados.')
    if kind=='reactivacion':
        st.caption('Coherencia del historial: se ajustan automáticamente la racha VIP cuando no hay reingresos previos, el promedio y la variación de depósitos al editar el último depósito, y la variación de GGR si el historial tiene dos meses. Los demás atributos conservan el perfil de referencia.')
        changed=[{'Atributo vinculado':LABELS[f],'Valor original':base[f],'Valor utilizado':edited[f]} for f in base if f not in fields and edited[f]!=base[f]]
        if changed:
            with st.expander('Consultar ajustes automáticos de coherencia'):
                st.dataframe(pd.DataFrame(changed),hide_index=True,use_container_width=True)
    else:
        st.caption('Los 18 atributos restantes conservan el perfil de referencia.')
    try:
        current=predict(kind,bundle,edited)
    except ValueError as e:
        st.error(str(e))
        return
    a,b=st.columns(2)
    with a: tile('Probabilidad estimada original',f"{results[name]['score']:.2%}",'Perfil precargado')
    with b: tile('Variación de la estimación',f"{100*(current['score']-results[name]['score']):+.2f} pp",'Respecto al perfil original')
    score_panel(kind,current)
    st.button('Continuar con la predicción manual completa',key=f'load_profile_{kind}',on_click=load_manual_profile,args=(kind,edited),use_container_width=True)
    with st.expander('Comparar los cinco perfiles originales'):
        comparison=pd.DataFrame([{'Perfil':n,'Probabilidad estimada (%)':r['score']*100,'Umbral (%)':r['umbral']*100} for n,r in results.items()])
        st.bar_chart(comparison,x='Perfil',y='Probabilidad estimada (%)',color='#D8B974',use_container_width=True)
        st.dataframe(comparison.round(2),hide_index=True,use_container_width=True)
    with st.expander('Consultar los atributos completos de los cinco perfiles'):
        st.dataframe(profile_table(kind,bundle,{n:r['entrada'].iloc[0].to_dict() for n,r in results.items()}),hide_index=True,use_container_width=True)
    st.caption('Los escenarios no constituyen una evaluación de desempeño ni recomendaciones de intervención. Solo comprueban la inferencia con entradas ficticias.')

# One-at-a-time sensitivity: intentionally restrict to numeric variables that
# can vary independently under simple domain and calendar constraints.
def _sensitivity_ranges(kind,base):
    if kind=='churn':
        return {
            'recencia_fin_mes': list(range(0,min(21,31-base['dias_activos_mes'])+1)),
            'dias_activos_mes': list(range(max(1,1+base['delta_dias_activos']),min(31-base['recencia_fin_mes'],31+base['delta_dias_activos'])+1)),
            'deposito_mes': sorted(set([max(0.,base['delta_deposito'],base['deposito_mes']*factor) for factor in (0.5,.75,1.,1.25,1.5)])),
            'ggr_slot_mes': sorted(set([base['ggr_slot_mes']+shift for shift in (-200.,-100.,0.,100.,200.)])),
        }
    max_absence=min(5,8-base['meses_vip_historicos']-base['reactivaciones_previas'])
    # For the historical averages, keep the other observed months nonnegative.
    dep_min=max(0.,base['delta_deposito_ultimo_mes'])
    dep_max=(base['meses_vip_historicos']*base['deposito_promedio_historico']+base['delta_deposito_ultimo_mes'])/2
    days_min=max(1,1+base['delta_dias_activos_ultimo_mes'],math.ceil((base['meses_vip_historicos']*base['dias_activos_promedio_historico']+base['delta_dias_activos_ultimo_mes']-(base['meses_vip_historicos']-2)*31)/2))
    days_max=min(31-base['recencia_fin_ultimo_mes'],31+base['delta_dias_activos_ultimo_mes'],int((base['meses_vip_historicos']*base['dias_activos_promedio_historico']+base['delta_dias_activos_ultimo_mes']-(base['meses_vip_historicos']-2))/2))
    options = {
        'meses_fuera_vip': list(range(1,max_absence+1)),
        'recencia_fin_ultimo_mes': list(range(0,min(21,31-base['dias_activos_ultimo_mes'])+1)),
        'dias_activos_ultimo_mes': list(range(days_min,days_max+1)),
        'deposito_ultimo_mes': sorted(set([min(dep_max,max(dep_min,base['deposito_ultimo_mes']*factor)) for factor in (.5,.75,1.,1.25,1.5)])),
        'ggr_general_ultimo_mes': sorted(set([base['ggr_general_ultimo_mes']+shift for shift in (-200.,-100.,0.,100.,200.)])),
    }
    # A two-month history fixes last-month quantities when both mean and delta are held fixed.
    if base['meses_vip_historicos']==2:
        for f in ('dias_activos_ultimo_mes','deposito_ultimo_mes','ggr_general_ultimo_mes'):
            options.pop(f,None)
    return {f:vals for f,vals in options.items() if len(set(vals+[base[f]]))>1}

def sensitivity_ranges(kind,base):
    bundle = bundle_for(kind)
    result = {}
    for f, values in _sensitivity_ranges(kind,base).items():
        allowed = []
        for value in sorted(set(values + [base[f]])):
            try:
                row = validated_row(kind,bundle,dict(base,**{f:value}))
                if not outside_demo(kind,row):
                    allowed.append(value)
            except ValueError:
                continue
        if len(allowed) > 1:
            result[f] = allowed
    return result


def sensitivity_results(kind,bundle,base,variable,values):
    original=predict(kind,bundle,base)
    rows=[]
    for value in sorted(set(values+[base[variable]])):
        result=predict(kind,bundle,dict(base,**{variable:value}))
        before=original['entrada'].iloc[0]; after=result['entrada'].iloc[0]
        # Confirm that preprocessing at inference did not alter other inputs.
        for f in bundle['features']:
            if f!=variable:
                assert (pd.isna(before[f]) and pd.isna(after[f])) or before[f]==after[f]
        rows.append({'Valor':value,'Probabilidad estimada (%)':result['score']*100,'Umbral (%)':result['umbral']*100,'Cambio (pp)':(result['score']-original['score'])*100,'Clase':result['clase']})
    return original,pd.DataFrame(rows)

def sensitivity_page(kind,bundle):
    st.subheader('Análisis de sensibilidad · una variable a la vez')
    st.caption(probability_label(kind)+' · '+event_description(kind))
    st.write('Selecciona un perfil ficticio y una variable. El modelo vuelve a calcular la probabilidad estimada para cada valor del eje horizontal; todas las demás entradas permanecen constantes. Es una exploración local del modelo, no una estimación causal.')
    profiles=synthetic_profiles(kind)
    name=st.selectbox('Perfil sintético de referencia',list(profiles),key=f'sensitivity_profile_{kind}')
    description,base=profiles[name]
    st.caption(description)
    ranges=sensitivity_ranges(kind,base)
    if not ranges:
        st.info('No hay variaciones individuales coherentes dentro de los intervalos de demostración para este perfil.')
        return
    variable=st.selectbox('Variable que se modifica',list(ranges),format_func=lambda f:LABELS[f],key=f'sensitivity_variable_{kind}_{name}')
    original,table=sensitivity_results(kind,bundle,base,variable,ranges[variable])
    a,b,c=st.columns(3)
    with a: tile('Probabilidad estimada base',f"{original['score']:.2%}",'Perfil de referencia')
    with b: tile('Atributos fijos',len(bundle['features'])-1,'Sin modificación')
    with c: tile('Umbral',f"{original['umbral']:.2%}",'Umbral original')
    st.caption(f"Valor base: {base[variable]:g} · Variable analizada: {LABELS[variable]}")
    # Plot with an explicit linear numeric axis, not equally spaced categories.
    import altair as alt
    long=table.melt(id_vars=['Valor'],value_vars=['Probabilidad estimada (%)','Umbral (%)'],var_name='Serie',value_name='Porcentaje')
    plot=alt.Chart(long).mark_line(point=True).encode(
        x=alt.X('Valor:Q',title=LABELS[variable],scale=alt.Scale(zero=False)),
        y=alt.Y('Porcentaje:Q',title='Probabilidad estimada (%)',scale=alt.Scale(domain=[0,100])),
        color=alt.Color('Serie:N',scale=alt.Scale(domain=['Probabilidad estimada (%)','Umbral (%)'],range=['#D8B974','#CF806B'])),
        tooltip=['Serie:N',alt.Tooltip('Valor:Q'),alt.Tooltip('Porcentaje:Q',format='.2f')]
    ).properties(height=320)
    st.altair_chart(plot,use_container_width=True)
    st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    with st.expander('Ver atributos fijos del perfil base'):
        st.dataframe(profile_table(kind,bundle,{'Perfil base':original['entrada'].iloc[0].to_dict()}),hide_index=True,use_container_width=True)
    st.info('Se muestran variaciones coherentes dentro de los intervalos conservadores de demostración; no garantizan que todas las combinaciones estén representadas en entrenamiento. Las diferencias son cambios en la salida del estimador, no efectos reales ni probabilidades calibradas.')

def page_model(kind):
    bundle=bundle_for(kind)
    is_churn=kind=='churn'
    st.markdown('#### '+('♠ Análisis 01 · Pérdida de calificación VIP' if is_churn else '♦ Análisis 02 · Reingreso al segmento VIP'))
    st.caption('Mes de referencia M cerrado → resultado en M+1. '+event_description(kind))
    st.caption('Los porcentajes son estimaciones del modelo para la clase positiva; no se ha demostrado su calibración.')
    st.caption('Los intervalos de demostración son conservadores y no representan los extremos exactos del entrenamiento. Los casos incoherentes se rechazan; los escenarios fuera de estos intervalos se identifican como exploratorios.')
    c1,c2,c3=st.columns(3)
    with c1: tile('Algoritmo','Votación soft' if is_churn else 'Regresión logística','Ensamble de tres estimadores' if is_churn else 'Clasificador lineal')
    with c2: tile('Atributos',len(bundle['features']),'Variables de entrada')
    with c3: tile('Umbral de decisión',f"{bundle['umbral']*100:.2f}%",'Determinado con datos de desarrollo')
    mode=st.radio('Modalidad de análisis',['Perfiles sintéticos','Predicción manual','Análisis de sensibilidad'],horizontal=True,key=f'mode_{kind}')
    if mode=='Predicción manual':
        if st.session_state.pop(f'profile_notice_{kind}',False): st.success('Perfil completo cargado. Puedes modificar sus atributos y calcular la probabilidad estimada.')
        manual_page(kind,bundle)
    elif mode=='Perfiles sintéticos': profiles_page(kind,bundle)
    else: sensitivity_page(kind,bundle)

def manual_page(kind,bundle):
    is_churn=kind=='churn'
    st.button('Restablecer ejemplo sintético', key=f'reset_{kind}',
              on_click=reset_synthetic_example, args=(kind,))
    revision = st.session_state.get(f'form_revision_{kind}', 0)
    if st.session_state.pop(f'reset_notice_{kind}', False):
        st.success('Ejemplo sintético restablecido. Pulsa Calcular probabilidad estimada para generar un nuevo resultado.')
    defaults = st.session_state.get(f'manual_defaults_{kind}', DEFAULTS[kind])
    st.caption('El cálculo usa todos los atributos, incluso los grupos cerrados. Los valores son ficticios; los importes usan las unidades de la fuente. Los campos se mantienen en su escala original: el modelo aplica sus propias transformaciones.')
    if is_churn: st.caption('Si no venía del mes anterior, se asigna cambio de nivel no aplicable y los deltas se codifican en cero según el preprocesamiento del modelo.')
    if is_churn: st.caption('Según la confirmación del responsable del análisis, perfilado se calcula con información disponible hasta el cierre del mes M, sin meses posteriores. Resultado exclusivamente demostrativo.')
    else: st.caption('Si la racha previa es de un mes, los tres deltas se tratan como faltantes estructurales. No se simula actividad durante la ausencia.')
    with st.form(f'form_{kind}_{revision}'):
        values={}
        for i,(name,fields) in enumerate(GROUPS[kind]):
            with st.expander(name,expanded=i==0):
                cols=st.columns(3)
                for j,f in enumerate(fields):
                    with cols[j%3]: values[f]=field(kind,f,bundle,revision,defaults)
        submitted=st.form_submit_button('Calcular probabilidad estimada',use_container_width=True)
    if submitted:
        st.session_state[f'manual_defaults_{kind}']=dict(values)
        try: st.session_state[f'result_{kind}']=predict(kind,bundle,values)
        except ValueError as e: st.session_state.pop(f'result_{kind}',None); st.error(str(e))
        except Exception as e: st.session_state.pop(f'result_{kind}',None); st.error(f'No se pudo ejecutar el modelo: {type(e).__name__}. Revisa las dependencias y la entrada.')
    if f'result_{kind}' in st.session_state:
        result=st.session_state[f'result_{kind}']
        score_panel(kind,result)
    else: st.caption('Completa los parámetros o utiliza el ejemplo ficticio precargado y pulsa Calcular probabilidad estimada.')


def ranking_page():
    st.markdown('### Reactivación VIP · evaluación por ranking')
    st.caption('Agosto de 2026 · evaluación retrospectiva · resultados agregados del notebook')
    n, positives = 2323, 214
    baseline = positives / n
    evidence = {5: (117, 33), 10: (233, 58), 20: (465, 85), 30: (697, 116), 50: (1162, 155), 100: (2323, 214)}
    st.write('Explora cómo se concentran los reingresos VIP observados al ordenar retrospectivamente los registros por su probabilidad estimada de reactivación (score de ordenamiento). No se simula una intervención ni se generan recomendaciones individuales.')
    pct = st.select_slider('Fracción superior del ranking histórico (%)', options=list(evidence), value=10, key='react_ranking_pct')
    k, tp = evidence[pct]
    precision, recall = tp / k, tp / positives
    expected = k * baseline
    a,b,c,d = st.columns(4)
    with a: tile('Lift observado', f'{precision / baseline:.2f}x', 'Respecto de la tasa general')
    with b: tile('Precisión@K', f'{precision:.1%}', f'{tp} reingresos de {k} registros')
    with c: tile('Recall@K', f'{recall:.1%}', f'{tp} de {positives} eventos observados')
    with d: tile('Referencia aleatoria', f'{expected:.1f}', 'Eventos esperados en igual tamaño de muestra')
    st.markdown('**Tasa de reingreso observada**')
    for label, value, color in [('Ranking histórico',precision,'#d8b974'),('Referencia aleatoria',baseline,'#659687')]:
        st.markdown(f'<div style="margin:10px 0 4px;display:flex;justify-content:space-between"><span>{label}</span><strong>{value:.2%}</strong></div><div style="height:14px;background:#29382f;border-radius:8px;overflow:hidden"><div style="width:{value*100:.3f}%;height:100%;background:{color}"></div></div>',unsafe_allow_html=True)
    st.caption('Barras sobre escala 0–100 %. La referencia es la prevalencia del evento en agosto (9,21 %).')
    with st.expander('Ver tabla completa de evaluación retrospectiva'):
        st.dataframe([{'Fracción superior':f'{f}%', 'Registros':k0, 'Reingresos':t0, 'Precisión':f'{t0/k0:.2%}', 'Recall':f'{t0/positives:.2%}', 'Lift':f'{(t0/k0)/baseline:.2f}x'} for f,(k0,t0) in evidence.items()],hide_index=True,use_container_width=True)
    st.info('AP = 0,193 frente a prevalencia 0,0921 (2,09 veces). Brier = 0,0864 frente a referencia constante 0,0842: la calibración no está demostrada. El ranking describe asociación retrospectiva; no prueba causalidad, incremento de ingresos ni utilidad prospectiva.')
    st.caption('Fuente: resultados agregados de la evaluación de agosto. No se incluyen registros, estimaciones individuales ni identificadores.')

def research_page():
    st.subheader('Research Lab · Ciclo VIP')
    st.write('Dos líneas de investigación complementarias, con la misma importancia dentro del ciclo de vida. La evidencia actual y las oportunidades de mejora se interpretan por separado.')
    tc,tr=st.tabs(['♠ Churn VIP Intelligence','♦ Reactivation VIP Intelligence'])
    with tc:
        st.markdown('''<div class="research"><div class="eyebrow">EVIDENCIA ACTUAL</div><h3>♠ Pérdida de calificación VIP</h3><p>La fuente registra directamente el comportamiento durante los meses VIP. Esta mayor disponibilidad de información y una clase positiva más frecuente favorecen el estudio de la pérdida de calificación.</p></div>''',unsafe_allow_html=True)
        c=json.loads((ROOT/'metricas_churn.json').read_text())
        a,b,d=st.columns(3)
        with a: tile('Recall',f"{c['recall']:.1%}",'Cobertura de pérdidas observadas')
        with b: tile('ROC-AUC',f"{c['roc_auc']:.3f}",'Discriminación retrospectiva')
        with d: tile('Prevalencia','41,07 %','Septiembre · 414 de 1.008 registros')
        st.write('Churn presenta mayor capacidad de discriminación y clasificación con los datos actuales. Esto no demuestra que una intervención evite una pérdida de calificación. Persisten falsos positivos y se requiere validación prospectiva. Según la confirmación del responsable del análisis, perfilado se calcula al cierre de cada mes, sin información posterior.')
        st.subheader('Próximas líneas de estudio')
        st.write('Ampliar el horizonte temporal, estudiar estabilidad por nivel VIP, verificar la procedencia temporal de los atributos y evaluar calibración y cambios en la distribución de los datos.')
    with tr:
        st.markdown('''<div class="research"><div class="eyebrow">POTENCIAL DE INVESTIGACIÓN</div><h3>♦ Reingreso al segmento VIP</h3><p>El retorno es menos frecuente y durante la ausencia no se observa el comportamiento del usuario. La señal de ordenamiento encontrada permite plantear nuevas preguntas y ampliar la investigación, sin afirmar que el modelo esté listo para producción.</p></div>''',unsafe_allow_html=True)
        a,b,c,d=st.columns(4)
        with a: tile('Lift · Top 5 %','3,06x','Concentración retrospectiva')
        with b: tile('AP frente a referencia','2,09x','0,193 frente a 0,0921')
        with c: tile('Base analítica','9.331','Observaciones usuario–mes')
        with d: tile('Experimentación','15','Configuraciones evaluadas')
        st.write('En agosto, el reingreso tuvo una prevalencia de 9,21 %. El 5 % superior contiene 33 eventos de 117 registros (28,21 %), frente a 10,8 esperados al azar. Se muestran todas las fracciones, no solo la de mayor lift.')
        ranking_page()
        st.subheader('Qué sabemos y qué falta demostrar')
        st.write('El modelo presenta una señal retrospectiva de ordenamiento, pero su precisión individual es 17,32 %, su recall 43,46 % y su ROC-AUC 0,675. El Brier de 0,0864 no mejora la referencia constante de 0,0842. El ranking no implica calibración ni eficacia de intervenciones.')
        st.subheader('Próximas líneas de estudio')
        st.write('Ampliar el histórico, evaluar nuevas fuentes autorizadas, estudiar el tiempo hasta reingreso con métodos de supervivencia, comprobar disponibilidad temporal de variables y validar en meses nuevos. El mayor margen de investigación se relaciona con las limitaciones de información y la menor frecuencia del evento.')
    st.caption('Toda ampliación requiere controles de privacidad y juego responsable. Las líneas futuras no representan resultados ya demostrados.')


def metrics_page():
    c=json.loads((ROOT/'metricas_churn.json').read_text()); r=json.loads((ROOT/'metricas_reactivacion.json').read_text())['test_retrospectivo']
    st.subheader('Evaluación de dos transiciones complementarias')
    st.write('Ambos modelos tienen la misma importancia en el proyecto. Churn muestra mayor discriminación con los datos disponibles; reingreso estudia un evento menos frecuente con menor observabilidad durante la ausencia. La evaluación conserva todas las métricas y considera la prevalencia de cada población.')
    tc,tr=st.tabs(['♠ Churn VIP Intelligence','♦ Reactivation VIP Intelligence'])
    with tc:
        st.caption('Septiembre · reproducción compatible · evaluación retrospectiva · prevalencia 41,07 %')
        a,b,d=st.columns(3)
        with a: tile('Recall',f"{c['recall']:.1%}",'Cobertura de pérdidas VIP observadas')
        with b: tile('ROC-AUC',f"{c['roc_auc']:.3f}",'Discriminación')
        with d: tile('Average Precision',f"{c['ap']:.3f}",'Referencia aleatoria: 0,4107')
        a,b=st.columns(2)
        with a: st.metric('Precisión',f"{c['precision']:.1%}")
        with b: st.metric('F1',f"{c['f1']:.3f}")
        st.write('La cobertura es alta en esta evaluación, pero existen falsos positivos. El responsable del análisis confirmó que perfilado se calcula hasta el cierre de cada mes, sin información futura.')
    with tr:
        st.caption('Agosto · evaluación retrospectiva · prevalencia 9,21 %')
        a,b,d=st.columns(3)
        with a: tile('Lift · Top 10 %','2,70x','Concentración de reingresos observados')
        with b: tile('ROC-AUC',f"{r['ROC-AUC']:.3f}",'Discriminación')
        with d: tile('Average Precision',f"{r['AP']:.3f}",'Referencia aleatoria: 0,0921')
        a,b,d=st.columns(3)
        with a: st.metric('Precisión',f"{r['Precisión']:.1%}")
        with b: st.metric('Recall',f"{r['Recall']:.1%}")
        with d: st.metric('F1',f"{r['F1']:.3f}")
        st.write('El ranking complementa la clasificación binaria, no la reemplaza. La calibración no está demostrada. Research Lab · Ciclo VIP desarrolla la evidencia completa.')
    st.divider()
    st.subheader('Alcance metodológico')
    st.write('Churn: votación soft con LR, MLP y Gradient Boosting; SMOTENC durante entrenamiento. Reactivación: regresión logística sin sobremuestreo; antiguos VIP ausentes en M. Ambos estudian calificación VIP en M+1, no abandono o retorno al juego.')
    st.write('Churn se reprodujo con hiperparámetros y umbral originales en scikit-learn 1.8.0. Las métricas corresponden a entrenamiento enero–agosto y evaluación septiembre; el artefacto desplegado se ajustó con enero–septiembre y no conserva el remuestreador ajustado. Reactivación conserva el modelo del notebook: entrenamiento febrero–junio, validación julio y evaluación retrospectiva agosto.')
    st.warning('Limitaciones: agosto ya consultado; calibración no demostrada; histórico limitado; poca evidencia en Oro y Diamante. No es un sistema operativo validado.')
    st.markdown('**Privacidad y juego responsable:** perfiles ficticios, sin registros individuales ni recomendaciones de contacto o incentivos. Los artefactos requieren autorización del titular de los datos.')


def roadmap_page():
    st.subheader('Development Roadmap')
    st.caption('Propuestas de evolución, no compromisos ni funcionalidades productivas.')
    stages=[('V1.0 · Fundamentos predictivos','Implementado en código','Dos análisis supervisados, validación temporal y prototipo web.'),('V1.1 · Experimentación y explicabilidad','Implementado en código','Cinco perfiles sintéticos por modelo con personalización rápida, predicción manual, sensibilidad local y ranking histórico.'),('V2.0 · Evolución de ambos modelos','Investigación propuesta','Churn: verificar atributos temporales, estabilidad y calibración. Reingreso: ampliar el histórico y la información autorizada disponible durante la ausencia; estudiar la señal de retorno.'),('V2.1 · Time-to-event Analytics','Investigación propuesta','Analizar tiempo hasta pérdida o reingreso VIP mediante métodos de supervivencia y censura.'),('V3.0 · Model Reliability','Investigación propuesta','Validación prospectiva, calibración, drift, privacidad y juego responsable.')]
    for title,status,desc in stages:
        st.markdown(f'<div class="tile"><small>{html.escape(status)}</small><div class="value" style="font-size:23px">{html.escape(title)}</div><p>{html.escape(desc)}</p></div>',unsafe_allow_html=True)
    st.caption('La agenda de investigación es futura; el módulo informativo está incluido en esta versión. La última interfaz requiere verificación en Streamlit Cloud.')


def home_page():
    st.subheader('VIP Lifecycle Intelligence')
    st.write('Dos modelos, una visión integral: comprender tanto la pérdida de calificación VIP como el reingreso al segmento. Ambas transiciones tienen la misma importancia en la plataforma, aunque presentan desafíos predictivos diferentes.')
    st.markdown('''<div class="life"><div class="node"><strong>♠ VIP activo</strong><p>Calificación observada en M</p></div><div class="arrow">→<small>Churn</small></div><div class="node"><strong>◇ Fuera del segmento</strong><p>Ausencia de calificación VIP</p></div><div class="arrow">→<small>Reactivación</small></div><div class="node"><strong>♦ Reingreso VIP</strong><p>Recalificación observada</p></div></div>''',unsafe_allow_html=True)
    st.caption('Esquema conceptual de estados observables. Estar fuera del segmento no significa haber dejado de jugar.')
    a,b=st.columns(2)
    with a:
        tile('♠ Línea analítica 01','Churn VIP Intelligence','Votación soft · pérdida de calificación VIP')
        st.markdown('**Mayor capacidad predictiva actual**')
        st.write('La actividad del mes VIP es observable: frecuencia, recencia, variables económicas y evolución histórica. Esto favorece el aprendizaje de patrones asociados a la pérdida de calificación.')
        tile('Recall · evaluación retrospectiva','79,7 %','Cobertura de pérdidas VIP observadas')
        st.caption('Prevalencia: 41,07 % · 414 eventos de 1.008 registros evaluados.')
    with b:
        tile('♦ Línea analítica 02','Reactivation VIP Intelligence','Regresión logística · reingreso VIP')
        st.markdown('**Mayor margen de investigación futura**')
        st.write('El retorno es menos frecuente y la actividad durante la ausencia no es observable. Aun con esta restricción, el modelo encuentra una señal de ordenamiento que merece mayor investigación.')
        tile('Lift · Top 5 % retrospectivo','3,06x','Concentración de reingresos frente a la referencia')
        st.caption('Prevalencia: 9,21 % · 214 eventos de 2.323 registros evaluados.')
    st.subheader('Dos desafíos complementarios')
    st.write('Anticipar la pérdida de calificación mientras el usuario aún pertenece al segmento es conceptualmente distinto de estudiar su retorno tras una ausencia. La hipótesis de que conservar una relación existente es más sencillo que recuperarla es razonable como contexto de negocio, pero este estudio no mide la eficacia ni el costo de intervenciones. Los resultados muestran diferencias de observabilidad, prevalencia y desempeño predictivo; no una comparación causal de retención y reingreso.')
    st.subheader('Evolución del ciclo VIP')
    a,b=st.columns(2)
    with a: tile('Churn · continuidad','Validación y fiabilidad','Verificar atributos temporales, estabilidad, calibración y generalización.')
    with b: tile('Reingreso · continuidad','Ampliación del conocimiento','Profundizar en el histórico y la ausencia, con fuentes autorizadas y validación futura.')
    st.write('Explora ambos modelos mediante cinco perfiles ficticios completos, personalización rápida, predicción manual y sensibilidad. Research Lab reúne las evidencias y las líneas futuras; Evaluación y metodología conserva todas las métricas y limitaciones.')
    st.info('Prototipo de investigación, no plataforma de apuestas. Probabilidades estimadas sin calibración demostrada; no ingresar información confidencial ni utilizar para decisiones sobre personas.')

def team_profile_page(person):
    profile = TEAM_PROFILES[person]
    st.button('← Volver a la plataforma',key='team_back',on_click=close_team_profile)
    st.markdown(f'''<div class="profile-head">
      <div class="profile-initials">{html.escape(profile['initials'])}</div>
      <div><div class="eyebrow">EQUIPO DE DESARROLLO · PERFIL PROFESIONAL</div>
      <h2>{html.escape(profile['name'])}</h2>
      <p>{html.escape(profile['profession'])} · {html.escape(profile['university'])}</p></div>
      </div>''',unsafe_allow_html=True)
    a,b=st.columns([3,2])
    with a:
        st.subheader('Perfil profesional')
        st.write(profile['bio'])
        st.subheader('Participación en VIP Intelligence')
        tile('Equipo de desarrollo',profile['role'],'Iniciativa colaborativa que integra economía, estadística y ciencia de datos para estudiar el ciclo de vida VIP mediante aprendizaje automático.')
    with b:
        st.subheader('Formación')
        tile('Título profesional',profile['profession'],profile['university'])
        st.subheader('Áreas de interés')
        for interest in profile['interests']:
            icon = INTEREST_ICONS.get(interest, 'statistics')
            st.markdown(f'<div class="profile-interest"><span class="interest-icon interest-{icon}" aria-hidden="true"></span><span class="text">{html.escape(interest)}</span></div>',unsafe_allow_html=True)
    st.divider()
    st.caption('VIP Intelligence integra perspectivas de economía, estadística y ciencia de datos para estudiar el ciclo de vida del segmento VIP.')
    other = 'julian' if person == 'daniel' else 'daniel'
    st.button('Ver perfil de '+TEAM_PROFILES[other]['short'],key='team_other',on_click=open_team_profile,args=(other,))


if active_person in TEAM_PROFILES: team_profile_page(active_person)
elif section=='Inicio · Ciclo de vida': home_page()
elif section=='Churn VIP Intelligence': page_model('churn')
elif section=='Reactivation VIP Intelligence': page_model('reactivacion')
elif section=='Research Lab · Ciclo VIP': research_page()
elif section=='Development Roadmap': roadmap_page()
else: metrics_page()
with st.container(key='team_footer'):
    st.markdown('<div class="footer">VIP INTELLIGENCE · EQUIPO DE DESARROLLO · MACHINE LEARNING</div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.button('Daniel Holguín',key='team_footer_daniel',on_click=open_team_profile,args=('daniel',))
    with b:
        st.button('Julián Vega',key='team_footer_julian',on_click=open_team_profile,args=('julian',))