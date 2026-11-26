"""
Graphical interface of the mother machine pipeline (runs in the web browser, on your own computer).

Start it with the launcher (start_windows.bat / start_mac.command) or from the scripts folder:
    streamlit run interfaz.py

Everything it does can also be done with the programs or the notebook; it writes the same files:
  - Stacks/canal_imagenes.csv         channel of each image set by hand (when two fluorescences are equally bright)
  - Stacks/imagenes_descartadas.csv   images left out
  - Stacks/interfaz/                  settings, progress and messages of the last run
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import generar_stacks as GS  # noqa: E402
import ejecutar_pipeline as EP  # noqa: E402  (explanations of the errors)

st.set_page_config(page_title='Mother machine pipeline', page_icon='🔬', layout='wide')
RECIENTES = Path.home() / '.mother_machine_interfaz.json'
PASOS = [('stacks', '1. Aligned stacks'), ('canales', '2. Channels'), ('celulas', '3. Cells and lineage'),
         ('cajas', '4. Boxes on the stacks'), ('resumen', '5. Summary table'), ('excel', "6. Mothers' Excel"),
         ('fluorescencia', '7. Fluorescence')]
POR_PAGINA_PARES, POR_PAGINA_IMG = 12, 36   # repeated pairs / thumbnails shown at once (more: pages)


# ---------------------------------------------------------------------------------------------- helpers
def leer_json(f, defecto=None):
    try:
        return json.loads(Path(f).read_text())
    except Exception:
        return {} if defecto is None else defecto


def escribir_json(f, d, seguro=False):
    """Writes a settings file; seguro=True: if it cannot be written, nothing happens (the error is shown elsewhere)."""
    try:
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(f).with_suffix('.tmp'); tmp.write_text(json.dumps(d, indent=1)); tmp.replace(f)
    except Exception:
        if not seguro:
            raise


def mostrar_error(e, titulo='Something went wrong'):
    """An error in plain words (what happened / what to do), with the technical details folded."""
    que, consejo = EP.explicar(e)
    st.error(f'**{titulo}:** {que}\n\n**What to do:** {consejo}')
    with st.expander('Technical details (for whoever maintains the pipeline)'):
        st.code(''.join(traceback.format_exception(e)), language=None)


def no_se_puede_escribir(carpeta):
    """None if files can be written in carpeta (it is created if needed); otherwise the exception."""
    try:
        Path(carpeta).mkdir(parents=True, exist_ok=True)
        prueba = Path(carpeta) / f'.prueba_{os.getpid()}'; prueba.write_text('x'); prueba.unlink()
        return None
    except Exception as e:
        return e


def paginar(n, por_pagina, clave):
    """Page selector when there are more than por_pagina items; returns the slice to show."""
    if n <= por_pagina:
        return slice(0, n)
    paginas = (n + por_pagina - 1) // por_pagina
    k = st.selectbox(f'Page (of {paginas}; {por_pagina} at a time — save your choices before changing page)',
                     range(paginas), key=clave,
                     format_func=lambda i: f'{i + 1}: items {i * por_pagina + 1}–{min(n, (i + 1) * por_pagina)} of {n}')
    return slice(k * por_pagina, min(n, (k + 1) * por_pagina))


def abrir(ruta):
    """Opens a file or folder with the default application of the computer."""
    ruta = str(ruta)
    try:
        if sys.platform.startswith('win'):
            os.startfile(ruta)  # noqa: S606
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', ruta])
        else:
            subprocess.Popen(['xdg-open', ruta])
    except Exception as e:
        st.error(f'Could not open {ruta}: {e}')


def elegir_carpeta():
    """Folder dialog of the operating system (in a separate process, so it does not block the interface)."""
    codigo = ('import tkinter as tk; from tkinter import filedialog; r = tk.Tk(); r.withdraw(); '
              'r.attributes("-topmost", True); print(filedialog.askdirectory(title="Folder with the images of the experiment"))')
    try:
        out = subprocess.run([sys.executable, '-c', codigo], capture_output=True, text=True, timeout=600)
        return out.stdout.strip() or None
    except Exception:
        return None


def vivo(pid):
    if not pid:
        return False
    if sys.platform.startswith('win'):
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)); ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259                                          # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    try:                                                                  # a finished child that was not collected
        r, _ = os.waitpid(int(pid), os.WNOHANG)
        return r == 0
    except ChildProcessError:
        return True


def matar(pid):
    if sys.platform.startswith('win'):
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except Exception:
                pass


@st.cache_data(max_entries=4000, show_spinner=False)
def miniatura(ruta, mtime, ancho=300, pagina=None, rgb=False):
    """Small 8-bit version of an image (or of one page of a stack) for display."""
    import tifffile
    from PIL import Image
    with tifffile.TiffFile(ruta) as tf:
        a = tf.pages[pagina or 0].asarray()
    if rgb and a.ndim == 3:
        im = Image.fromarray(a.astype(np.uint8))
    else:
        a = a.astype(np.float32); lo, hi = np.percentile(a[::4, ::4], [0.5, 99.8])
        im = Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8))
    h = int(im.height * ancho / im.width)
    return np.asarray(im.resize((ancho, h)))


def ver_miniatura(col, ruta, ancho, caption, pagina=None, rgb=False):
    """Shows a thumbnail; if the image cannot be read, a short message instead of an error."""
    ruta = Path(ruta)
    try:
        col.image(miniatura(str(ruta), ruta.stat().st_mtime, ancho, pagina, rgb), caption=caption)
    except Exception as e:
        col.warning(f'{ruta.name} cannot be shown ({type(e).__name__}): it may be damaged, or still being copied.')


def n_paginas(ruta):
    import tifffile
    with tifffile.TiffFile(ruta) as tf:
        return len(tf.pages)


def inventario(imagenes, stacks, fluos):
    """Inventory of the images (GS.inventario). The brightness of each image is kept in
    Stacks/interfaz/medianas.csv, so the images are read only the first time (with a progress bar)."""
    f = stacks / 'interfaz' / 'medianas.csv'
    med = {}
    if f.exists():
        try:
            t = pd.read_csv(f, dtype={'archivo': str}); med = dict(zip(t.archivo, t.mediana))
        except Exception:
            med = {}
    nuevas = [x for x in os.listdir(imagenes) if GS.PATRON.match(x) and x not in med]
    barra = st.progress(0.0, text='Reading the images…') if len(nuevas) > 50 else None

    def prog(i, n):
        if barra is not None:
            barra.progress(min(i / max(n, 1), 1.0), text=f'Reading the images (only the first time): {i} of {n}')
    inv, umbral = GS.inventario(imagenes, list(fluos), progreso=prog, medianas=med)
    if barra is not None:
        barra.empty()
    if nuevas:
        try:
            f.parent.mkdir(parents=True, exist_ok=True); inv[['archivo', 'mediana']].to_csv(f, index=False)
        except Exception:
            pass
    return inv, umbral, list(inv.attrs.get('ilegibles', []))


def posiciones_de(imagenes):
    """Positions from the file names only (fast)."""
    return sorted({m.group(1) for x in os.listdir(imagenes) if (m := GS.PATRON.match(x))})


def fluorescencias_de(fila):
    """Fluorescence files that belong to a row of _registro.csv (columns archivo_<FLUO>)."""
    return [str(v) for k, v in fila.items() if k.startswith('archivo_') and k != 'archivo_BF'
            and isinstance(v, str) and v and not v.startswith('SIN_')]


def clave_carpeta(carpeta):
    fs = [f for f in Path(carpeta).iterdir() if GS.PATRON.match(f.name)]
    return (len(fs), max((f.stat().st_mtime for f in fs), default=0))


def duenios_fluo(inv):
    """For each bright-field image, the fluorescence images that belong to it (same position, closer than the
    pairing window of the position: 60 s, less if the position was imaged very often)."""
    bf = inv[inv.canal == 'BF']; fl = inv[inv.canal != 'BF']; d = {}
    for p, g in fl.groupby('pos'):
        b = bf[bf.pos == p]
        if b.empty: continue
        w = GS.ventanas(inv[inv.pos == p])['pareja']
        for _, f in g.iterrows():
            dt = (b.hora - f.hora).dt.total_seconds().abs()
            if dt.min() <= w:
                d.setdefault(b.archivo[dt.idxmin()], []).append(f.archivo)
    return d


def leer_descartadas(stacks):
    f = stacks / 'imagenes_descartadas.csv'
    if f.exists():
        try:
            t = pd.read_csv(f, dtype=str).fillna('')
        except Exception as e:
            st.warning(f'Stacks/imagenes_descartadas.csv cannot be read ({type(e).__name__}): it is ignored. If you '
                       'edited it in Excel, save it again as CSV (comma separated) with the columns archivo, motivo.')
            return {}
        if 'archivo' not in t:
            st.warning('Stacks/imagenes_descartadas.csv has no column "archivo": it is ignored.')
            return {}
        return dict(zip(t.archivo, t.get('motivo', [''] * len(t))))
    return {}


def guardar_descartadas(stacks, d, inv=None):
    """Writes imagenes_descartadas.csv; positions whose stack already exists are marked to be redone."""
    viejo = leer_descartadas(stacks)
    stacks.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(archivo=list(d), motivo=list(d.values()))).to_csv(stacks / 'imagenes_descartadas.csv', index=False)
    cambiados = set(viejo) ^ set(d)
    pos = sorted({a.split('_')[0] for a in cambiados})
    rehacer = [p for p in pos if list(stacks.glob(f'{p}-*-BF.tif'))]
    if rehacer:
        f = stacks / 'interfaz' / 'rehacer_stacks.txt'; f.parent.mkdir(parents=True, exist_ok=True)
        actual = set(f.read_text().split()) if f.exists() else set()
        f.write_text(' '.join(sorted(actual | set(rehacer))))
    return rehacer


def recordar(carpeta):
    d = leer_json(RECIENTES, {'recientes': []}); r = [c for c in d.get('recientes', []) if c != carpeta]
    d['recientes'] = [carpeta] + r[:9]
    try:
        escribir_json(RECIENTES, d)
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------- sidebar
st.sidebar.title('🔬 Mother machine')
if 'carpeta' not in st.session_state:
    rec = leer_json(RECIENTES, {'recientes': []}).get('recientes', [])
    st.session_state.carpeta = rec[0] if rec else ''
if st.sidebar.button('📂 Choose the images folder…', help='Choose the folder with the microscope images of one experiment',
                     width='stretch'):
    r = elegir_carpeta()
    if r:
        st.session_state.carpeta = r
        st.session_state.pop('campo_carpeta', None)
carpeta = st.sidebar.text_input('Images folder of the experiment', value=st.session_state.carpeta, key='campo_carpeta',
                                help='The folder with all the .tif images of one experiment (all positions and times). '
                                     'The results go to the folder Stacks next to it. You can paste the path.')
carpeta = carpeta.strip().strip('"').strip("'").strip()          # a pasted path often comes with quotes
if carpeta.startswith('file://'):
    carpeta = carpeta[7:]
st.session_state.carpeta = carpeta
rec = leer_json(RECIENTES, {'recientes': []}).get('recientes', [])
if rec:
    elegida = st.sidebar.selectbox('Recent experiments', [''] + rec, index=0, format_func=lambda x: x or '—')
    if elegida and elegida != carpeta:
        st.session_state.carpeta = elegida; st.session_state.pop('campo_carpeta', None); st.rerun()

IMAGENES = Path(carpeta).expanduser() if carpeta else None
problema = None
if IMAGENES:
    try:
        EP.comprobar_carpeta(IMAGENES)
    except EP.ErrorPipeline as e:
        problema = e
    except Exception as e:                                         # e.g. no permission to list the folder
        problema = EP.ErrorPipeline(*EP.explicar(e))
if not IMAGENES or problema:
    st.title('Mother machine pipeline')
    st.info('Choose the folder with the images of an experiment in the panel on the left (**Choose the images folder…**). '
            'The images must be named `<position>_<yymmdd>_<hhmmss>_anything.tif`, e.g. '
            '`04_260925_103958_Regrowth_BF_00300_.tif`; the results are written to the folder `Stacks` next to it.')
    if problema:
        st.error(f'**{problema}**\n\n{problema.consejo}')
        sug = getattr(problema, 'sugerida', None)
        if sug and st.button(f'Use {sug}', type='primary'):
            st.session_state.carpeta = sug; st.session_state.pop('campo_carpeta', None); st.rerun()
    st.stop()
recordar(str(IMAGENES))
STACKS = IMAGENES.parent / 'Stacks'; CANALES = STACKS / 'Canales'; LINAJE = STACKS / 'Linaje'; INTERFAZ = STACKS / 'interfaz'
AJUSTES = INTERFAZ / 'ajustes_interfaz.json'
aj = leer_json(AJUSTES, {})
st.sidebar.caption(f'Results: `{STACKS}`')
SIN_ESCRITURA = no_se_puede_escribir(INTERFAZ)
if SIN_ESCRITURA is not None:
    st.sidebar.error('The results folder cannot be written here (' + EP.explicar(SIN_ESCRITURA)[0] + ') You can look at '
                     'the images, but not run the pipeline: copy the experiment to a folder of your own (not read-only, '
                     'not a USB stick being removed) and choose it again.')
if st.sidebar.button('Open the results folder', disabled=not STACKS.exists()):
    abrir(STACKS)
st.sidebar.divider()
st.sidebar.subheader('Fluorescence')
solo_bf = st.sidebar.checkbox('Bright field only (no fluorescence images)', value=aj.get('solo_bf', False))
fluo_txt = st.sidebar.text_input('Fluorescence names, from the brightest to the dimmest', value=aj.get('fluo', 'PI'),
                                 disabled=solo_bf, help='e.g. "PI", or "GFP, PI" when there are two. They are told '
                                 'apart by brightness, or by time in 1 · Images if they are equally bright.')
FLUOS = [f.strip() for f in fluo_txt.replace(';', ',').split(',') if f.strip()] or ['PI']
if aj.get('fluo') != fluo_txt or aj.get('solo_bf') != solo_bf:
    aj.update(fluo=fluo_txt, solo_bf=solo_bf); escribir_json(AJUSTES, aj, seguro=True)

st.sidebar.divider()
PAGINAS = ['1 · Images', '2 · Run', '3 · Check alignment', '4 · Results', 'Help']
PAGINA = st.sidebar.radio('Go to', PAGINAS, key='pagina')

# ---------------------------------------------------------------------------------------------- 1. images
def pagina_imagenes():
    st.header('Images of the experiment')
    with st.spinner('Loading…'):
        try:
            inv, umbral, ilegibles = inventario(IMAGENES, STACKS, tuple(FLUOS))
        except FileNotFoundError:
            inv, ilegibles = pd.DataFrame(), []
    todas = sorted(p.name for p in IMAGENES.glob('*.tif*'))
    if ilegibles:
        st.warning(f'{len(ilegibles)} image{"s" if len(ilegibles) > 1 else ""} cannot be read (damaged or not completely '
                   'copied) and will be ignored: ' + ', '.join(ilegibles[:6]) + (' …' if len(ilegibles) > 6 else '')
                   + '. Copy them again from the microscope computer if you need them.')
    if inv.empty:
        st.error(f'There are {len(todas)} .tif files but none has the expected name '
                 '(`<position>_<yymmdd>_<hhmmss>_anything.tif`). Examples: ' + ', '.join(todas[:3]))
        st.stop()
    raros = len(todas) - len(inv) - len(ilegibles)
    if raros > 0:
        st.warning(f'{raros} of {len(todas)} files do not have the expected name and are ignored.')
    inv_auto = inv.copy()
    if solo_bf:
        inv['canal'] = 'BF'
    inv = GS.aplicar_canales(inv, STACKS) if (STACKS / 'canal_imagenes.csv').exists() and not solo_bf else inv
    desc = leer_descartadas(STACKS)
    inv['descartada'] = inv.archivo.isin(desc)

    tabla = inv[~inv.descartada].groupby('pos').agg(imagenes=('archivo', 'size'), primera=('hora', 'min'), ultima=('hora', 'max'))
    for c in ['BF'] + ([] if solo_bf else FLUOS):
        tabla[c] = inv[~inv.descartada & (inv.canal == c)].groupby('pos').size().reindex(tabla.index).fillna(0).astype(int)
    tabla['discarded'] = inv[inv.descartada].groupby('pos').size().reindex(tabla.index).fillna(0).astype(int)
    tabla['primera'] = tabla.primera.dt.strftime('%H:%M'); tabla['ultima'] = tabla.ultima.dt.strftime('%H:%M')
    a, b, c = st.columns(3)
    a.metric('Images', len(inv)); b.metric('Positions', inv.pos.nunique())
    c.metric('Discarded', int(inv.descartada.sum()))
    st.dataframe(tabla.rename(columns={'imagenes': 'images', 'primera': 'first', 'ultima': 'last'}), width='stretch',
                 height=min(38 * (len(tabla) + 1), 400))
    if (inv.groupby('pos').size() < GS.POS_MIN_IMAGENES).any():
        st.caption(f'Positions with fewer than {GS.POS_MIN_IMAGENES} images are ignored (tests, stray images).')

    if not solo_bf:
        st.subheader('Bright field and fluorescence')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.2))
        colores = {'BF': '#555555'} | {f: c for f, c in zip(FLUOS, ['#2ca02c', '#d62728', '#1f77b4', '#9467bd'])}
        for cn, g in inv.groupby('canal'):
            ax.scatter(g.hora, g.mediana, s=6, label=f'{cn} ({len(g)})', color=colores.get(cn, '#ff7f0e'))
        ax.set_yscale('log'); ax.set_ylabel('image brightness (median)'); ax.legend(fontsize=8, markerscale=2)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M')); ax.set_xlabel('time of the image')
        ax.grid(alpha=0.3); st.pyplot(fig, width='stretch'); plt.close(fig)
        st.caption('Each dot is one image. Bright-field images are the brightest; the fluorescence ones are told apart '
                   'by brightness. If two fluorescences overlap (e.g. GFP and PI), assign them by time below.')
        with st.expander('Assign the fluorescence by time (when two fluorescences are equally bright)',
                         expanded=(STACKS / 'canal_imagenes.csv').exists()):
            reglas0 = pd.DataFrame(aj.get('reglas', []), columns=['fluorescence', 'from', 'to']).astype(str)
            st.write('Fluorescence images taken between these times (HH:MM, both included) belong to the fluorescence '
                     'of their row; add one row per round (click the empty row), e.g. PI from 16:36 to 16:46. Look at the '
                     'times in the plot above or in the images below.')
            reglas = st.data_editor(reglas0, num_rows='dynamic', key='reglas', width='stretch', column_config={
                'fluorescence': st.column_config.SelectboxColumn(options=FLUOS, required=True),
                'from': st.column_config.TextColumn(help='HH:MM'), 'to': st.column_config.TextColumn(help='HH:MM')})
            c1, c2 = st.columns(2)
            ultima = c1.selectbox('The last fluorescence image of each position is', ['(no rule)'] + FLUOS,
                                  index=(['(no rule)'] + FLUOS).index(aj.get('ultima', '(no rule)'))
                                  if aj.get('ultima', '(no rule)') in ['(no rule)'] + FLUOS else 0)
            resto = c2.selectbox('All the other fluorescence images are', FLUOS,
                                 index=FLUOS.index(aj['resto']) if aj.get('resto') in FLUOS else 0)
            nuevo = inv_auto.copy()
            esfl = nuevo.canal != 'BF'
            nuevo.loc[esfl, 'canal'] = resto
            hm = nuevo.hora.dt.strftime('%H:%M')
            malas = []
            for _, r in reglas.dropna().iterrows():
                desde, hasta = str(r['from']).strip().zfill(5), str(r['to']).strip().zfill(5)
                if len(desde) != 5 or len(hasta) != 5 or desde[2] != ':' or hasta[2] != ':':
                    malas.append(f'{desde}–{hasta}'); continue
                nuevo.loc[esfl & (hm >= desde) & (hm <= hasta), 'canal'] = r['fluorescence']
            if ultima != '(no rule)':
                ult = nuevo[esfl].groupby('pos').hora.idxmax()
                nuevo.loc[ult.values, 'canal'] = ultima
            if malas:
                st.error('Write the times as HH:MM: ' + ', '.join(malas))
            prev = nuevo[esfl].groupby(['pos', 'canal']).size().unstack(fill_value=0)
            prev.index.name = 'position'; prev.columns.name = 'channel'
            st.write('Fluorescence images per position with these rules:')
            st.dataframe(prev.T, width='stretch')
            c1, c2 = st.columns(2)
            if c1.button('Save this assignment', type='primary'):
                STACKS.mkdir(parents=True, exist_ok=True)
                nuevo[['archivo', 'canal']].to_csv(STACKS / 'canal_imagenes.csv', index=False)
                aj.update(reglas=reglas.dropna().to_dict('records'), ultima=ultima, resto=resto); escribir_json(AJUSTES, aj)
                st.success('Saved in Stacks/canal_imagenes.csv. It is used from now on when the stacks are made '
                           '(redo step 1 if they were already made).'); st.rerun()
            if c2.button('Go back to the assignment by brightness', disabled=not (STACKS / 'canal_imagenes.csv').exists()):
                (STACKS / 'canal_imagenes.csv').unlink(); st.rerun()

    st.subheader('Repeated images')
    bf = inv[(inv.canal == 'BF')].sort_values(['pos', 'hora'])
    pares, rapidas = [], {}
    for p, g in bf.groupby('pos'):
        v = GS.ventanas(inv[inv.pos == p])            # windows adapted to how often this position was imaged
        if np.isfinite(v['intervalo']) and v['repetidas'] < GS.MAX_SEGUNDOS:      # rounds faster than every ~4 min
            rapidas[p] = v
        g = g.reset_index(drop=True); dt = g.hora.diff().dt.total_seconds()
        for i in np.where(dt < v['sospechosas'])[0]:
            pares.append((p, g.loc[i - 1], g.loc[i], dt[i], dt[i] < v['repetidas']))
    duenio = duenios_fluo(inv)
    if rapidas:
        ej = next(iter(rapidas.values()))
        st.caption(f'{len(rapidas)} position{"s were" if len(rapidas) > 1 else " was"} imaged often (e.g. every '
                   f'{ej["intervalo"]:.0f} s): there, only images taken less than {ej["sospechosas"]:.0f} s apart count as '
                   'repeated, so consecutive frames of a fast time-lapse are not taken for repeated photos.')
    if not pares:
        st.write('No position has two bright-field images taken suspiciously close in time.')
    else:
        n_auto = sum(x[4] for x in pares)
        st.write(f'{len(pares)} times a position has two bright-field images much closer in time than its usual interval '
                 '(less than 4 min with rounds every ≥ 16 min): a retaken photo or a photo of another field of the chip. '
                 'Tick the one to leave out (its fluorescence goes with it).'
                 + (f' In {n_auto} of them the two are only seconds apart: if you tick none, the pipeline keeps one by '
                    'itself.' if n_auto else ''))
        pos_rep = sorted({x[0] for x in pares})
        if len(pos_rep) > 1:
            filtro = st.selectbox('Show the pairs of', ['all positions'] + pos_rep, key='rep_pos',
                                  format_func=lambda x: x if x == 'all positions' else f'position {x}')
            if filtro != 'all positions':
                pares = [x for x in pares if x[0] == filtro]
        nuevo_desc = dict(desc)
        for p, a1, a2, dt_, auto in pares[paginar(len(pares), POR_PAGINA_PARES, 'rep_pag')]:
            cols = st.columns([1, 2, 2])
            cols[0].markdown(f'**Position {p}**  \n{a1.hora:%H:%M:%S} / {a2.hora:%H:%M:%S}  \n{dt_:.0f} s apart'
                             + ('  \n*(one is kept automatically)*' if auto else ''))
            for col, x in zip(cols[1:], (a1, a2)):
                ver_miniatura(col, IMAGENES / x.archivo, 360, x.archivo)
                fuera = col.checkbox('Leave out', value=x.archivo in desc, key=f'rep_{x.archivo}')
                for a in [x.archivo] + duenio.get(x.archivo, []):
                    if fuera: nuevo_desc.setdefault(a, 'repeated image (chosen in the interface)')
                    else: nuevo_desc.pop(a, None)
        if nuevo_desc != desc and st.button('Save the repeated images to leave out', type='primary'):
            try:
                red = guardar_descartadas(STACKS, nuevo_desc)
            except Exception as e:
                mostrar_error(e, 'Could not save the list of images to leave out'); return
            st.success('Saved.' + (f' The stacks of positions {", ".join(red)} will be redone in step 1.' if red else ''))
            st.rerun()

    st.subheader('Look at the images of a position')
    pos_sel = st.selectbox('Position', sorted(inv.pos.unique()), key='pos_img')
    g = inv[(inv.pos == pos_sel) & (inv.canal == 'BF')].sort_values('hora').reset_index(drop=True)
    st.caption(f'{len(g)} bright-field images. Tick an image to leave it out (out of focus, another field of the chip, '
               'bubble…), together with its fluorescence image.')
    nuevo_desc = dict(desc); ncol = 6
    trozo = paginar(len(g), POR_PAGINA_IMG, f'img_pag_{pos_sel}')
    for i0 in range(trozo.start, trozo.stop, ncol):
        cols = st.columns(ncol)
        for col, (_, x) in zip(cols, g.iloc[i0:min(i0 + ncol, trozo.stop)].iterrows()):
            ver_miniatura(col, IMAGENES / x.archivo, 240, f'{_ + 1}. {x.hora:%H:%M:%S}')
            fuera = col.checkbox('Leave out', value=x.archivo in desc, key=f'img_{x.archivo}')
            for a in [x.archivo] + duenio.get(x.archivo, []):
                if fuera: nuevo_desc.setdefault(a, 'left out in the interface')
                else: nuevo_desc.pop(a, None)
    if nuevo_desc != desc:
        if st.button(f'Save the images to leave out ({len(nuevo_desc)} in total)', type='primary', key='guardar_img'):
            try:
                red = guardar_descartadas(STACKS, nuevo_desc)
            except Exception as e:
                mostrar_error(e, 'Could not save the list of images to leave out'); return
            st.success('Saved in Stacks/imagenes_descartadas.csv.' +
                       (f' The stacks of positions {", ".join(red)} will be redone in step 1.' if red else ''))
            st.rerun()

# ---------------------------------------------------------------------------------------------- 2. run
def pagina_ejecutar():
    st.header('Run the pipeline')
    proc = leer_json(INTERFAZ / 'proceso.json', {})
    estado = leer_json(INTERFAZ / 'estado.json', {})
    activo = vivo(proc.get('pid')) and estado.get('estado', 'en marcha') == 'en marcha'
    if SIN_ESCRITURA is not None:
        st.error('The pipeline cannot run because the results folder cannot be written (see the panel on the left).')
    posiciones = posiciones_de(IMAGENES)
    c1, c2 = st.columns([2, 1])
    with c1:
        sel = st.multiselect('Positions (empty = all)', posiciones, default=aj.get('posiciones', []), disabled=activo)
        st.write('Steps:')
        cols = st.columns(3); pasos = {}
        for k, (clave, nombre) in enumerate(PASOS):
            pasos[clave] = cols[k % 3].checkbox(nombre, value=aj.get('pasos', {}).get(clave, True), disabled=activo,
                                                key=f'paso_{clave}')
    with c2:
        st.write('Alignment (step 1):')
        zona = st.radio('Region used to align', ['numeros', 'imagen'], disabled=activo,
                        index=1 if aj.get('zona') == 'imagen' else 0,
                        format_func=lambda z: 'Chip numbers (usual)' if z == 'numeros' else 'Whole image',
                        help='Use the whole image when the stage drifts a lot and the chip numbers leave the image.')
        margen = st.number_input('Maximum shift searched (px)', 20, 400, int(aj.get('margen', 80)),
                                 step=10, disabled=activo, help='80 is usually enough; 160 if the stage drifts a lot. '
                                 'Larger jumps are found anyway with a wide search.')
        if zona == 'imagen' and margen < 160:
            st.caption('With the whole image, a maximum shift of 160 px is usually better.')
        rehacer = st.checkbox('Redo the steps even if they were already done', value=False, disabled=activo)
    pend = (INTERFAZ / 'rehacer_stacks.txt').read_text().split() if (INTERFAZ / 'rehacer_stacks.txt').exists() else []
    if pend:
        st.info(f'The stack{"s" if len(pend) > 1 else ""} of position{"s" if len(pend) > 1 else ""} {", ".join(pend)} '
                'will be redone in step 1 (images were left out after they were made).')
        conzip = [p for p in pend if list(CANALES.glob(f'{p}-*_canales_BF_cajas.zip'))]
        if conzip:
            st.warning(f'Positions {", ".join(conzip)} have boxes corrected by hand: after redoing the stack the channels '
                       'may move, check them in Fiji.')
    b1, b2, b3 = st.columns(3)
    libre = None
    try:
        libre = shutil.disk_usage(STACKS if STACKS.exists() else STACKS.parent).free
    except OSError:
        pass
    if libre is not None and libre < 2e9:
        st.warning(f'Only {libre / 1e9:.1f} GB free on the disk of the experiment: the results may not fit.')
    if b1.button('▶ Start', type='primary', disabled=activo or SIN_ESCRITURA is not None, width='stretch'):
        if not any(pasos.values()):
            st.error('Choose at least one step.')
        elif libre is not None and libre < 300e6:
            st.error(f'There is almost no free space on the disk ({libre / 1e6:.0f} MB). Free some space first.')
        else:
            cfg = dict(carpeta_imagenes=str(IMAGENES), posiciones=sel or None, solo_bf=True if solo_bf else None,
                       fluo=FLUOS, rehacer=rehacer, pasos=pasos, zona=zona, margen=int(margen))
            aj.update(posiciones=sel, pasos=pasos, zona=zona, margen=int(margen)); escribir_json(AJUSTES, aj)
            escribir_json(INTERFAZ / 'ajustes.json', cfg)
            if (INTERFAZ / 'parar').exists(): (INTERFAZ / 'parar').unlink()
            try:
                log = open(INTERFAZ / 'registro.txt', 'w', encoding='utf-8')
                log.write(f'Started {datetime.now():%Y-%m-%d %H:%M:%S}\n'); log.flush()
                kw = dict(creationflags=0x08000000) if sys.platform.startswith('win') else dict(start_new_session=True)
                env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
                escribir_json(INTERFAZ / 'estado.json', dict(estado='en marcha', inicio=time.time(), nombre_paso='Starting…'))
                p = subprocess.Popen([sys.executable, '-u', str(SCRIPTS / 'ejecutar_pipeline.py'), str(INTERFAZ / 'ajustes.json')],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=str(SCRIPTS), env=env, **kw)
                escribir_json(INTERFAZ / 'proceso.json', dict(pid=p.pid, inicio=time.time()))
            except Exception as e:
                escribir_json(INTERFAZ / 'estado.json', {}, seguro=True)
                mostrar_error(e, 'The pipeline could not be started')
            else:
                st.toast('Started'); time.sleep(1); st.rerun()
    if b2.button('⏸ Stop after this position', disabled=not activo, width='stretch'):
        (INTERFAZ / 'parar').write_text('stop'); st.toast('It will stop when the current position is finished.')
    if b3.button('⏹ Stop now', disabled=not activo, width='stretch'):
        matar(proc.get('pid')); time.sleep(1)
        e = leer_json(INTERFAZ / 'estado.json', {}); e.update(estado='parado', mensaje='Stopped by the user')
        if e.get('pos') and e.get('paso'):                  # what was half done is redone next time
            if e['paso'] == 'stacks':
                f = INTERFAZ / 'rehacer_stacks.txt'; actual = set(f.read_text().split()) if f.exists() else set()
                f.write_text(' '.join(sorted(actual | {e['pos']})))
            else:
                fz = leer_json(INTERFAZ / 'rehacer_pasos.json', {}); fz.setdefault(e['paso'], [])
                if e['pos'] not in fz[e['paso']]: fz[e['paso']].append(e['pos'])
                escribir_json(INTERFAZ / 'rehacer_pasos.json', fz)
        escribir_json(INTERFAZ / 'estado.json', e); st.rerun()

    @st.fragment(run_every=2)
    def progreso():
        proc = leer_json(INTERFAZ / 'proceso.json', {}); e = leer_json(INTERFAZ / 'estado.json', {})
        if not e:
            st.caption('Not run yet from the interface.'); return
        f = INTERFAZ / 'registro.txt'
        try:
            lineas = f.read_text(encoding='utf-8', errors='replace').splitlines() if f.exists() else []
        except OSError:
            lineas = []
        ahora = time.time()
        en_marcha = e.get('estado') == 'en marcha' and vivo(proc.get('pid'))
        cerrado = e.get('estado') == 'en marcha' and not en_marcha       # the program ended without saying so
        t = (e.get('fin') or ahora) - e.get('inicio', ahora)
        dur = f'{int(t // 3600)} h {int(t % 3600 // 60)} min' if t >= 3600 else f'{int(t // 60)} min {int(t % 60)} s'
        if en_marcha:
            n, i = e.get('n') or 0, e.get('i') or 0
            txt = f"**{e.get('nombre_paso', '')}**" + ((f" — position {e.get('pos')} ({i + 1} of {n})" if e.get('pos')
                                                          else f' — {i} of {n}') if n else '')
            st.progress(min(i / n, 1.0) if n else 0.0, text=f'{txt} · {dur}')
            quieto = ahora - e.get('actualizado', e.get('inicio', ahora))
            latido = ahora - e.get('latido', e.get('actualizado', ahora))
            if 'latido' in e and latido > 120:
                st.warning(f'The program has given no sign of life for {latido / 60:.0f} min. If the computer went to '
                           'sleep, it goes on when it wakes up. If it stays like this, press **Stop now** and then '
                           '**Start**: the finished work is kept.')
            elif quieto > 300:
                st.info(f'Still on {e.get("nombre_paso", "this step")}' + (f', position {e["pos"]}' if e.get('pos') else '')
                        + f', for {quieto / 60:.0f} min. Some positions take long (many channels or cells, a crowded '
                        'position in the tracking); the program is alive. If it goes beyond ~30 min, you can press '
                        '**Stop now** and leave this position out (Positions) to finish the others.')
        elif e.get('estado') == 'terminado':
            st.success(f'Finished in {dur}. See **3 · Check alignment** and **4 · Results** (panel on the left).')
        elif e.get('estado') == 'terminado con errores':
            st.warning(f'Finished in {dur}, but some positions or steps failed (table below). Everything else is done. '
                       'Fix what the table says and press **Start** again: only what is missing is redone.')
        elif e.get('estado') == 'parado':
            st.warning('Stopped. Press Start to continue: the steps already done are skipped.')
        elif e.get('estado') == 'error' or cerrado:
            if cerrado:
                ult = next((m for m in (re.match(r'^(?:[\w.]+\.)?(\w+(?:Error|Exception|Exit)): (.*)$', x)
                                        for x in reversed(lineas[-60:])) if m), None)
                if ult:
                    que, consejo = EP.explicar_texto(ult.group(1), ult.group(2))
                else:
                    que = 'The program closed unexpectedly, without an error message.'
                    consejo = ('This usually means the computer ran out of memory (the system closes the program '
                               'without warning) or the program was closed from outside. Close other programs and press '
                               '**Start**: finished work is kept. If it happens again at the same position, leave it out.')
                donde = e.get('nombre_paso', '') + (f', position {e["pos"]}' if e.get('pos') else '')
                if donde:
                    que += f' (it was at: {donde})'
            else:
                que, consejo = e.get('mensaje', ''), e.get('consejo', '')
            st.error(f'**Stopped:** {que}' + (f'\n\n**What to do:** {consejo}' if consejo else ''))
        errores = [x for x in e.get('errores', []) if not x.get('grave')]
        if errores:
            st.write(f'**Problems** ({len(errores)}): the run went on with the other positions.')
            grupos = {}                                  # the same problem in several positions: shown once
            for x in errores:
                clave = (x.get('nombre_paso', x.get('paso', '')), x.get('tipo', ''), x.get('consejo', ''))
                grupos.setdefault(clave, []).append(x)
            for (paso_, _, consejo), xs in list(grupos.items())[:20]:
                pos_ = [x['pos'] for x in xs if x.get('pos')]
                with st.container(border=True):
                    st.markdown(f'**{paso_}**' + (f' · position{"s" if len(pos_) > 1 else ""} {", ".join(pos_)}' if pos_ else '')
                                + f'  \n{xs[0].get("que", "")}' + (f' *(and {len(xs) - 1} more like this)*' if len(xs) > 1 else '')
                                + (f'  \n**What to do:** {consejo}' if consejo else ''))
        for a in e.get('avisos', []):
            st.caption('⚠️ ' + a)
        with st.expander('Messages of the program', expanded=en_marcha):
            st.code('\n'.join(lineas[-30:]) or ' ', language=None)
            if len(lineas) > 30:
                st.caption(f'Last 30 of {len(lineas)} lines; all of them in Stacks/interfaz/registro.txt')
        if not en_marcha and st.session_state.get('estaba_en_marcha'):
            st.session_state.estaba_en_marcha = False; st.rerun()
        st.session_state.estaba_en_marcha = en_marcha
    progreso()

# ---------------------------------------------------------------------------------------------- 3. alignment
def pagina_alineado():
    st.header('Check the alignment')
    fr = STACKS / 'resumen_stacks.csv'
    if not fr.exists():
        st.info('Run step 1 first.')
    else:
        try:
            r = pd.read_csv(fr, dtype={'pos': str})
            if not {'pos', 'slices', 'calidad_min'} <= set(r.columns):
                raise ValueError('columns missing')
        except Exception:
            st.error('The file Stacks/resumen_stacks.csv is damaged (was it opened and saved in Excel?).')
            st.write('Move it out of the Stacks folder and run step 1 again (2 · Run) with "Redo the steps even if they '
                     'were already done" ticked: it is written again.')
            return
        cols = [c for c in ['pos', 'slices', 'calidad_min', 'residuo_max_px', 'giro_max', 'dx_min', 'dx_max', 'dy_min',
                            'dy_max', 'slices_revisar'] if c in r]
        t = r[cols].rename(columns={'calidad_min': 'min. quality', 'residuo_max_px': 'max. residual (px)',
                                    'giro_max': 'max. rotation (°)', 'slices_revisar': 'frames to check'})
        st.write('One row per position. **Quality** = how well each frame matches the reference (1 = perfect; '
                 'below 0.8, look at it). **Residual** = shift left between consecutive frames after aligning '
                 '(should be 0–1 px).')
        t = t.fillna({'frames to check': ''}) if 'frames to check' in t else t
        sty = t.style.map(lambda v: 'background-color: #f8d7da' if isinstance(v, float) and v < 0.8 else '',
                          subset=['min. quality']).format({'min. quality': '{:.3f}', 'max. residual (px)': '{:.0f}',
                                                           'max. rotation (°)': '{:.2f}'}, na_rep='')
        st.dataframe(sty, width='stretch', hide_index=True, height=min(38 * (len(t) + 1), 420))
        pos_a = st.selectbox('Position', r.pos.tolist(), key='pos_ali',
                             index=int(np.argmin(r.calidad_min.values)) if 'calidad_min' in r else 0)
        stk = next(iter(STACKS.glob(f'{pos_a}-*-BF.tif')), None)
        reg = next(iter(STACKS.glob(f'{pos_a}-*_registro.csv')), None)
        if stk and reg:
            g = pd.read_csv(reg)
            g['hora'] = g.hora.astype(str).str[11:19]
            mal = g[(g.calidad < 0.85) | (g.get('residuo_px', 0) > 2) | (g.get('encaje_anterior', 1) < 0.8)]
            if len(mal):
                st.write(f'{len(mal)} frames of position {pos_a} may be badly aligned (quality < 0.85, residual > 2 px '
                         'or poor match with the previous frame). Compare them with the reference frame: if one shows '
                         'another field of the chip or is out of focus, leave it out.')
            else:
                st.success(f'All the frames of position {pos_a} align well. You can still look at any of them below.')
            ref = int(r.loc[r.pos == pos_a, 'slice_referencia'].iloc[0]) if 'slice_referencia' in r else 1
            ver = st.multiselect('Frames to look at', g.slice.tolist(), default=mal.slice.tolist()[:6], key=f'ver_{pos_a}')
            desc = leer_descartadas(STACKS); nuevo_desc = dict(desc)
            cols = st.columns(3)
            ver_miniatura(cols[0], stk, 420, f'reference frame {ref}', ref - 1)
            for k, s in enumerate(ver):
                x = g[g.slice == s].iloc[0]
                col = cols[(k + 1) % 3]
                ver_miniatura(col, stk, 420, f'frame {s} · {x.hora} · quality {x.calidad:.2f}'
                              + (f' · residual {x.residuo_px:.0f} px' if 'residuo_px' in x else ''), int(s) - 1)
                fuera = col.checkbox('Leave out this image', value=x.archivo_BF in desc, key=f'ali_{x.archivo_BF}')
                for a in [x.archivo_BF] + fluorescencias_de(x):
                    if fuera: nuevo_desc.setdefault(a, 'badly aligned (chosen in the interface)')
                    else: nuevo_desc.pop(a, None)
            if nuevo_desc != desc and st.button('Save the images to leave out', type='primary', key='guardar_ali'):
                try:
                    red = guardar_descartadas(STACKS, nuevo_desc)
                except Exception as e:
                    mostrar_error(e, 'Could not save the list of images to leave out'); return
                st.success('Saved. ' + (f'Run step 1 again (2 · Run): positions {", ".join(red)} will be redone, '
                                        'and the following steps after them.' if red else ''))
                st.rerun()
            with st.expander(f'All frames of position {pos_a}'):
                show = [c for c in ['slice', 'hora', 'archivo_BF', 'giro_grados', 'dy_px', 'dx_px', 'calidad', 'residuo_px',
                                    'encaje_anterior'] if c in g]
                st.dataframe(g[show], width='stretch', hide_index=True)

# ---------------------------------------------------------------------------------------------- 4. results
def pagina_resultados():
    st.header('Results')
    BF = {p.name.split('-')[0]: p for p in sorted(STACKS.glob('*-BF.tif'))}
    hechos = {p: r for p, r in BF.items() if (CANALES / f"{r.stem.replace('-BF', '')}_canales_BF_linaje_ciclos.csv").exists()}
    if not hechos:
        st.info('There are no lineages yet (step 3).')
    else:
        filas = []
        for p, r in hechos.items():
            base = r.stem.replace('-BF', '')
            K = pd.read_csv(CANALES / f'{base}_canales_BF_linaje_ciclos.csv')
            ok = (K.completo.astype(bool) & K.nace_por.eq('simétrica') & K.reparto.between(0.35, 0.65)
                  & (K.Ld_px / K.L0_px).between(1.4, 2.8))
            q = K[ok]; fin = K.final.astype(str)
            fila = {'position': p, 'cells': len(K), 'divisions': int(fin.str.startswith('se divide').sum()),
                    'disappear in the channel': int(fin.str.startswith('desaparece').sum()), 'valid cycles': len(q),
                    'cycle (min)': q.duracion_min.median(), 'L birth (px)': q.L0_px.median(),
                    'L division (px)': q.Ld_px.median(), 'rate (1/min)': q.tasa_por_min.median()}
            fd = CANALES / f'{base}_canales_BF_detector_centros.csv'
            if fd.exists():
                d = pd.read_csv(fd, usecols=['foto', 'confianza'])
                fila['doubtful boxes'] = (d.confianza < 0.6).mean()
                fr_ = d.groupby('foto').confianza.apply(lambda s: (s < 0.6).mean()).rolling(3, center=True, min_periods=1).mean()
                fila['frames with poor detection'] = int((fr_ >= 0.2).sum())
            filas.append(fila)
        T = pd.DataFrame(filas).set_index('position')
        st.write('Valid cycles: born and divided in the movie, symmetric birth, 35–65 % of the mother\'s length, '
                 'Ld/L0 between 1.4 and 2.8. **Doubtful boxes**: network confidence < 0.6; **frames with poor '
                 'detection**: ≥ 20 % doubtful boxes (mean of 3 frames) — treat the numbers of those frames with caution.')
        fmt = {c: '{:.3f}' for c in ['rate (1/min)', 'doubtful boxes'] if c in T} | \
              {c: '{:.1f}' for c in ['cycle (min)', 'L birth (px)', 'L division (px)'] if c in T}
        st.dataframe(T.style.format(fmt, na_rep='–'), width='stretch', height=min(38 * (len(T) + 1), 420))
        c1, c2, c3 = st.columns(3)
        if (STACKS / 'linaje_ciclos_todas.csv').exists() and c1.button('Open the table of all cells (CSV)'):
            abrir(STACKS / 'linaje_ciclos_todas.csv')
        if c2.button('Open the Excel folder', disabled=not (STACKS / 'Excel').exists()):
            abrir(STACKS / 'Excel')
        if c3.button('Open the folder of stacks with boxes', disabled=not LINAJE.exists()):
            abrir(LINAJE)
        crec = {p: CANALES / f"{r.stem.replace('-BF', '')}_canales_BF_crecimiento_posicion.csv" for p, r in hechos.items()}
        crec = {p: pd.read_csv(f) for p, f in crec.items() if f.exists()}
        if crec:
            st.subheader('Growth rate of each position')
            df = pd.concat([g.assign(position=p) for p, g in crec.items()])
            st.line_chart(df, x='tiempo_min', y='tasa_esperada_por_min', color='position',
                          x_label='time (min)', y_label='growth rate (1/min)', height=300)

        st.subheader('One position')
        pos_r = st.selectbox('Position', list(hechos), key='pos_res')
        r = hechos[pos_r]; base = r.stem.replace('-BF', '')
        lt = LINAJE / f'{r.stem}_linaje.tif'
        if lt.exists():
            n = n_paginas(lt)
            fr_sel = st.slider('Frame', 1, n, max(1, n // 2), key=f'foto_{pos_r}')
            ver_miniatura(st, lt, 1200, f'{lt.name} — frame {fr_sel} of {n}. Each cell is a coloured [ ] with its number; '
                          'dotted: the network did not see it and the tracking filled it in; dashed: it reaches the exit.',
                          fr_sel - 1, rgb=True)
            c1, c2 = st.columns(2)
            if c1.button('Open this stack (Fiji, with Bio-Formats)', key='abrir_lin'):
                abrir(lt)
            ce = CANALES / f'{base}_canales_BF.tif'
            if c2.button('Open the straightened channels (to correct boxes with the Fiji macro)', disabled=not ce.exists()):
                abrir(ce)
        png = STACKS / 'Kimogramas' / f'{base}_kimogramas.png'
        if png.exists():
            with st.expander('Kymographs (check that every channel is there, with its closed end and exit)'):
                st.image(str(png), width='stretch')

# ---------------------------------------------------------------------------------------------- help
def pagina_ayuda():
    st.header('How to use it')
    st.markdown('''
1. **Choose the folder** with the images of one experiment (panel on the left). The images must be named
   `<position>_<yymmdd>_<hhmmss>_anything.tif`. Write the names of the fluorescences if there are any.
2. **1 · Images**: check the number of images per position. If two fluorescences are equally bright (e.g. GFP and
   PI), assign them by the time of each round. Leave out repeated or wrong images (another field of the chip, out of focus).
3. **2 · Run**: choose the positions and steps and press **Start**. You can close the browser tab: it keeps running,
   and when you open the interface again you see the progress. Steps already done are skipped, so after stopping
   it just press Start again.
4. **3 · Check alignment**: positions with low quality or large residuals; look at their frames and leave out the bad ones,
   then run step 1 again (only those positions are redone).
5. **4 · Results**: summary per position, growth rate, and the stacks with one box per cell to check the lineage.

**Correcting boxes by hand** is done in Fiji with the macro `Cajas_Canales.ijm` (see `docs/training.md`): open the
straightened channels of a position, correct the boxes, and run step 3 again: the positions you corrected are redone
with your boxes.

**Where everything goes**: `Stacks/` next to the images folder (see `docs/outputs.md` for every file and column).
The images themselves are never modified.

**If something fails**: an error in one position does not stop the others; **2 · Run** shows a table with what
happened and what to do. Fix it and press Start again: only what is missing is redone. The full messages of the
last run are in `Stacks/interfaz/registro.txt` (send that file if you need help). See also `docs/gui.md`.
''')
    st.caption(f'Programs: {SCRIPTS}')


PAGINA_FUNCION = {'1 · Images': pagina_imagenes, '2 · Run': pagina_ejecutar, '3 · Check alignment': pagina_alineado,
                  '4 · Results': pagina_resultados, 'Help': pagina_ayuda}
try:
    PAGINA_FUNCION[PAGINA]()
except Exception as e:  # noqa: BLE001  (st.stop / st.rerun are not Exceptions and pass through)
    mostrar_error(e, 'This page could not be shown')
