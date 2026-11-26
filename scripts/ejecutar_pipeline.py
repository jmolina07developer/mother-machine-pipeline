"""
Runs the whole pipeline for one experiment, the same steps as pipeline_completo.ipynb, from a settings file.
The graphical interface (interfaz.py) starts it in the background; it can also be used from the terminal:

    python ejecutar_pipeline.py settings.json

settings.json (every key is optional except carpeta_imagenes):
    {"carpeta_imagenes": "/path/to/MyExperiment/Images",
     "posiciones": null,                 # null = all, or ["01", "02"]
     "solo_bf": null,                    # null = detect; true = bright field only
     "fluo": ["PI"],                     # fluorescence names, from the brightest to the dimmest
     "rehacer": false,                   # redo the steps even if their results exist
     "rehacer_stacks": [],               # positions whose stacks must be redone (also those listed in
                                         # Stacks/interfaz/rehacer_stacks.txt, written when images are discarded)
     "pasos": {"stacks": true, "canales": true, "celulas": true, "cajas": true,
               "resumen": true, "excel": true, "fluorescencia": true},
     "zona": "numeros",                  # alignment region: "numeros" (chip numbers) or "imagen" (whole image)
     "margen": 80}                       # maximum shift searched (px)

Progress goes to <experiment>/Stacks/interfaz/estado.json (step, position, i of n, state) and the messages to
standard output. Creating <experiment>/Stacks/interfaz/parar stops the run after the current position.

An error in one position does not stop the run: it is written (what happened and what to do) to the list `errores`
of estado.json and to the messages, and the run goes on with the next position; at the end the state is
"terminado con errores". Only errors that would happen again in every position (disk full, a missing package)
stop the run. estado.json also has `latido`, renewed every 15 s while the program is alive, so the interface can tell
a long step from a program that has hung or closed.
"""
import errno
import json
import os
import shutil
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PASOS = ['stacks', 'canales', 'celulas', 'cajas', 'resumen', 'excel', 'fluorescencia']
NOMBRE_PASO = {'inventario': 'Reading the images', 'areas': 'Checking that every image belongs to its position (a few minutes the first time)',
               'stacks': '1. Aligned stacks', 'canales': '2. Straightened channels', 'celulas': '3. Cells and lineage',
               'cajas': '4. Stacks with boxes', 'resumen': '5. Summary', 'excel': "6. Mothers' Excel files",
               'fluorescencia': '7. Fluorescence per cell'}
ZONA_IMAGEN = (0, 100000)          # the whole image as alignment region


class Parada(Exception):
    pass


class ErrorPipeline(Exception):
    """An error with an explanation for the user (same idea as generar_stacks.ErrorPipeline)."""
    def __init__(self, mensaje, consejo=''):
        super().__init__(mensaje); self.consejo = consejo


REINSTALAR = ('Install the packages again: run install_windows.bat / install_mac.command again (or, in a terminal, '
              '`pip install -r requirements.txt`), then check with `python check_install.py`.')
BUG = ('This is probably a bug in the program. Press Start again: if it fails in the same place, leave that position '
       'out (Positions) and send Stacks/interfaz/registro.txt to whoever maintains the pipeline.')


def explicar_texto(tipo, mensaje, num=None, archivo=None):
    """(what happened, what to do), in plain words, for an error given by its type name and message."""
    m = str(mensaje); ml = m.lower(); nombre_f = Path(str(archivo)).name if archivo else ''
    if tipo in ('MemoryError', '_ArrayMemoryError') or 'unable to allocate' in ml:
        return ('The computer ran out of memory (RAM).',
                'Close other programs (Fiji, a browser with many tabs…) and press Start again: what is finished is '
                'skipped. If it happens again, run fewer positions at a time.')
    if num == errno.ENOSPC or 'no space left' in ml:
        return ('The disk is full.', 'Free some space on the disk of the experiment and press Start again (what is '
                'finished is skipped). Each position needs roughly as much space again as its images.')
    if tipo == 'PermissionError' or num == errno.EACCES or 'permission denied' in ml:
        return (f'The program is not allowed to write or read {nombre_f or "a file"}.',
                'If that file is open in Excel, Fiji or another program, close it and press Start again. If the folder '
                'is read-only (shared, synced or on a USB disk), copy the experiment to a folder of your own.')
    if tipo in ('ModuleNotFoundError', 'ImportError'):
        return (f'A Python package is missing or broken ({m}).', REINSTALAR)
    if tipo == 'FileNotFoundError' or num == errno.ENOENT:
        return (f'A file is missing: {archivo or m}.',
                'It may have been moved, renamed or deleted while the program was running, or an earlier step did not '
                'finish for this position. Run again with the earlier steps ticked.')
    if 'tiff' in tipo.lower() or 'not a tiff' in ml or 'tiff file' in ml:
        return (f'An image is damaged or is not a valid TIFF ({m}).',
                'Copy the images again from the microscope computer, or leave the damaged image out in 1 · Images.')
    if tipo == 'ValueError' and ('same shape' in ml or 'could not broadcast' in ml):
        return ('The images of a position do not all have the same size.',
                'Some images were probably taken with another camera setting (binning, crop). Leave them out in '
                '1 · Images and press Start again.')
    if tipo == 'EmptyDataError' or 'no columns to parse' in ml:
        return ('A results table (CSV) is empty or damaged.',
                'Tick "Redo the steps even if they were already done" and run this position again.')
    if tipo == 'BadZipFile' or ('roi' in ml and ('imagej' in ml or 'zip' in ml)):
        return ('A file of boxes corrected in Fiji (_cajas.zip) is damaged.',
                'Save the boxes again from Fiji, or move that _cajas.zip out of the Canales folder to use the automatic boxes.')
    if 'onnxruntime' in ml or 'onnx' in tipo.lower():
        return (f'The cell detection network could not run ({m}).',
                'The file modelos/detector_centros.onnx may be damaged or onnxruntime badly installed. ' + REINSTALAR)
    if tipo == 'JSONDecodeError':
        return ('A settings file of the interface is damaged.', 'Press Start again (the settings are written again); '
                'if it persists, delete the folder Stacks/interfaz (the results are not lost).')
    if num == errno.EIO or 'input/output error' in ml:
        return ('The disk could not be read or written.', 'If the experiment is on an external or network disk, check '
                'that it is still connected, then press Start again.')
    return (f'Unexpected error inside the program ({tipo}: {m}).', BUG)


def explicar(e):
    """(what happened, what to do) for an exception."""
    if getattr(e, 'consejo', None) is not None and type(e).__name__ == 'ErrorPipeline':
        return str(e), e.consejo
    return explicar_texto(type(e).__name__, e, getattr(e, 'errno', None), getattr(e, 'filename', None))


def es_grave(e):
    """Errors that would happen again in every position: the run stops instead of going on."""
    return (isinstance(e, ImportError) or getattr(e, 'errno', None) == errno.ENOSPC
            or (isinstance(e, ErrorPipeline) and getattr(e, 'grave', False)))


class Estado:
    """Writes the progress to estado.json (read by the interface)."""
    def __init__(self, carpeta):
        self.carpeta = Path(carpeta); self.carpeta.mkdir(parents=True, exist_ok=True)
        self.f = self.carpeta / 'estado.json'; self.parar = self.carpeta / 'parar'
        if self.parar.exists():
            self.parar.unlink()
        self.d = dict(estado='en marcha', inicio=time.time(), paso='', nombre_paso='', pos='', i=0, n=0,
                      mensaje='', hechos=[], errores=[], avisos=[], pid=os.getpid())
        self.cerrojo = threading.Lock()

    def escribir(self):
        with self.cerrojo:
            self.d['latido'] = time.time()
            try:
                tmp = self.f.with_suffix('.tmp'); tmp.write_text(json.dumps(self.d, default=str)); tmp.replace(self.f)
            except OSError:          # e.g. the file is being read on Windows: written again at the next update
                pass

    def poner(self, **k):
        self.d.update(k); self.d['actualizado'] = time.time(); self.escribir()

    def latir(self, cada=15):
        """Renews `latido` every `cada` s in the background (the interface sees the program is alive)."""
        def bucle():
            while self.d.get('estado') == 'en marcha':
                time.sleep(cada); self.escribir()
        threading.Thread(target=bucle, daemon=True).start()

    def comprobar(self):
        if self.parar.exists():
            raise Parada()


def comprobar_carpeta(imagenes):
    """Checks the images folder before starting; raises ErrorPipeline with advice if something is wrong."""
    import re
    patron = re.compile(r'^(\d+)_(\d{6})_(\d{6})_.*\.tiff?$', re.I)
    if not imagenes.exists():
        raise ErrorPipeline(f'The folder {imagenes} does not exist.',
                            'Choose the images folder again (it may have been renamed, moved, or be on a disk that is not connected).')
    if not imagenes.is_dir():
        raise ErrorPipeline(f'{imagenes} is a file, not a folder.', 'Choose the folder that contains the images.')
    nombres = os.listdir(imagenes)
    if any(patron.match(x) for x in nombres):
        return
    subs = [x for x in nombres if (imagenes / x).is_dir() and any(patron.match(y) for y in os.listdir(imagenes / x))]
    if imagenes.name == 'Stacks' or 'interfaz' in nombres:
        e = ErrorPipeline('This is the results folder (Stacks), not the images folder.',
                          'Choose the folder with the microscope images, next to Stacks.')
        hermanas = [d for d in imagenes.parent.iterdir() if d.is_dir() and d != imagenes
                    and any(patron.match(y) for y in os.listdir(d))]
        e.sugerida = str(hermanas[0]) if len(hermanas) == 1 else None
        raise e
    if subs:
        e = ErrorPipeline(f'The images are not directly in {imagenes.name} but in its subfolder {subs[0]}.',
                          f'Choose the folder {imagenes / subs[0]}.')
        e.sugerida = str(imagenes / subs[0]); raise e
    tifs = [x for x in nombres if x.lower().endswith(('.tif', '.tiff'))]
    if tifs:
        raise ErrorPipeline(f'The folder has {len(tifs)} .tif files but none is named as expected (e.g. {tifs[0]}).',
                            'The images must be named <position>_<yymmdd>_<hhmmss>_anything.tif, e.g. '
                            '04_260925_103958_Regrowth_BF_00300_.tif (the name the microscope software gives them).')
    raise ErrorPipeline(f'There are no .tif images in {imagenes}.', 'Choose the folder with the microscope images of one experiment.')


def comprobar_espacio(imagenes, stacks, est, hacer_stacks):
    """Warns (or stops) if there is little free space on the disk of the results."""
    try:
        libre = shutil.disk_usage(stacks if stacks.exists() else stacks.parent).free
    except OSError:
        return
    if libre < 300e6:
        e = ErrorPipeline(f'There is very little free space on the disk ({libre / 1e6:.0f} MB).',
                          'Free some space (at least a few GB) and press Start again.'); e.grave = True
        raise e
    if hacer_stacks:
        try:
            tam = sum(f.stat().st_size for f in imagenes.iterdir() if f.suffix.lower() in ('.tif', '.tiff'))
        except OSError:
            return
        if libre < tam:
            aviso = (f'Only {libre / 1e9:.1f} GB free on the disk and the images take {tam / 1e9:.1f} GB: the results '
                     'may not fit. Free some space if it stops with "disk full".')
            print('WARNING: ' + aviso, flush=True); est.d['avisos'].append(aviso)


def ejecutar(cfg, est=None):
    imagenes = Path(cfg['carpeta_imagenes']).expanduser().resolve()
    stacks = imagenes.parent / 'Stacks'; canales = stacks / 'Canales'; linaje = stacks / 'Linaje'
    comprobar_carpeta(imagenes)
    est = est or Estado(stacks / 'interfaz')
    est.latir()
    try:
        import numpy as np  # noqa: F401
        import pandas as pd
        import generar_stacks as GS, canales_enderezados as CE, detectar_celulas as DC, stack_linaje as SL
        import excel_madres as EM, fluorescencia_linaje as FL
    except ImportError as e:
        raise ErrorPipeline(f'A Python package is missing or broken ({e}).', REINSTALAR) from e
    pasos = {p: bool(cfg.get('pasos', {}).get(p, True)) for p in PASOS}
    posiciones = cfg.get('posiciones') or None
    fluos = list(cfg.get('fluo') or ['PI']); fluos = [f.strip() for f in fluos if f.strip()] or ['PI']
    rehacer = bool(cfg.get('rehacer', False)); rehacer_stacks = set(cfg.get('rehacer_stacks') or [])
    f_rehacer = stacks / 'interfaz' / 'rehacer_stacks.txt'     # positions whose images were discarded after their stack
    if f_rehacer.exists():
        rehacer_stacks |= set(f_rehacer.read_text().split())
    f_forzar = stacks / 'interfaz' / 'rehacer_pasos.json'      # step and position interrupted by "Stop now": redone
    forzar = json.loads(f_forzar.read_text()) if f_forzar.exists() else {}

    def hecho_forzado(nombre, p):
        if p in forzar.get(nombre, []):
            forzar[nombre].remove(p); f_forzar.write_text(json.dumps(forzar))
    zona = ZONA_IMAGEN if cfg.get('zona') == 'imagen' else GS.ZONA_NUMEROS
    margen = int(cfg.get('margen') or GS.MARGEN_STACKS)
    print(f'Images : {imagenes}\nResults: {stacks}\nSteps  : ' + ', '.join(p for p in PASOS if pasos[p]), flush=True)
    comprobar_espacio(imagenes, stacks, est, pasos['stacks'])
    if pasos['celulas'] and not (Path(DC.__file__).parent / 'modelos').exists():
        raise ErrorPipeline('The folder scripts/modelos (the trained cell detector) is missing.',
                            'Download the pipeline again (the models come with it) or copy the modelos folder back.')

    def paso(nombre, i=0, n=0, pos=''):
        est.comprobar()
        est.poner(paso=nombre, nombre_paso=NOMBRE_PASO.get(nombre, nombre), i=i, n=n, pos=pos)

    def fallo(nombre, pos, e):
        """Records the error of one position (or step) and goes on; serious errors stop the run."""
        if isinstance(e, (Parada, KeyboardInterrupt, SystemExit)) or es_grave(e):
            raise e
        que, consejo = explicar(e)
        if type(e).__name__ != 'ErrorPipeline':          # the explained errors need no traceback
            print(f'\n--- technical details ({type(e).__name__}) ---', flush=True); traceback.print_exc(); sys.stdout.flush()
        donde = NOMBRE_PASO.get(nombre, nombre) + (f', position {pos}' if pos else '')
        print(f'ERROR in {donde}: {que}\n   What to do: {consejo}\n   The run goes on with the rest.\n', flush=True)
        est.d['errores'].append(dict(paso=nombre, nombre_paso=NOMBRE_PASO.get(nombre, nombre), pos=pos, que=que,
                                     consejo=consejo, tipo=type(e).__name__, hora=time.time()))
        est.poner()

    def bf_hechos():
        return {p.name.split('-')[0]: p for p in sorted(stacks.glob('*-BF.tif'))
                if not posiciones or p.name.split('-')[0] in posiciones}

    # 1. stacks
    if pasos['stacks']:
        paso('inventario')
        fm = stacks / 'interfaz' / 'medianas.csv'          # brightness already measured by the interface
        med = dict(zip(*pd.read_csv(fm, dtype={'archivo': str})[['archivo', 'mediana']].values.T)) if fm.exists() else {}
        inv, umbral = GS.inventario(imagenes, fluos, medianas=med,
                                    progreso=lambda i, n: est.poner(paso='inventario', nombre_paso=NOMBRE_PASO['inventario'],
                                                                    i=i, n=n, pos=''))
        inv = GS.aplicar_canales(inv, stacks)
        inv = GS.quitar_descartadas(inv, stacks)
        todas = sorted(inv.pos.unique()) if not posiciones else [p for p in posiciones if p in set(inv.pos)]
        hechos = bf_hechos()
        faltan = [p for p in todas if rehacer or p in rehacer_stacks or p not in hechos]
        if inv.attrs.get('ilegibles'):
            n_il = len(inv.attrs['ilegibles'])
            est.d['avisos'].append(f'{n_il} image{"s" if n_il > 1 else ""} cannot be read and {"were" if n_il > 1 else "was"} ignored: '
                                   + ', '.join(inv.attrs['ilegibles'][:5]) + (' …' if len(inv.attrs['ilegibles']) > 5 else ''))
        if posiciones and not todas:
            raise ErrorPipeline(f'None of the chosen positions ({", ".join(posiciones)}) has images.',
                                'Choose other positions in 2 · Run (or leave the list empty for all).')
        if faltan:
            paso('areas')
            try:
                inv, _ = GS.corregir_areas(imagenes, inv, stacks, progreso=lambda i, n: est.poner(i=i, n=n))
            except Exception as e:  # noqa: BLE001  the stacks can be made without this check
                fallo('areas', '', e)
                print('The check of the positions was skipped: each image keeps the position of its name.', flush=True)
            solo_bf = cfg.get('solo_bf')
            if solo_bf is None:
                solo_bf = not GS.hay_pi(inv)
            if solo_bf:
                inv['canal'] = 'BF'
            print(f'{len(inv)} images | ' + ('bright field only' if solo_bf else
                  f'BF: {(inv.canal == "BF").sum()}, fluorescence: {(inv.canal != "BF").sum()} ({", ".join(fluos)})'),
                  flush=True)
            for i, p in enumerate(faltan):
                paso('stacks', i, len(faltan), p)
                inv_pos = inv[inv.pos == p]
                if len(inv_pos) < GS.POS_MIN_IMAGENES:
                    print(f'Position {p}: only {len(inv_pos)} images (fewer than {GS.POS_MIN_IMAGENES}), ignored', flush=True)
                    continue
                nuevos = []
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        for inv_s in (GS.separar_series(imagenes, inv_pos) if solo_bf else [inv_pos]):
                            if len(inv_s) < GS.POS_MIN_IMAGENES: continue
                            nuevos.append(GS.generar_posicion(imagenes, inv_s, stacks, True, zona, margen, True, solo_bf,
                                                              fluos[0] if len(fluos) == 1 else fluos))
                except Exception as e:  # noqa: BLE001
                    fallo('stacks', p, e); continue
                if nuevos:
                    res = pd.DataFrame(nuevos)
                    f = stacks / 'resumen_stacks.csv'
                    if f.exists():
                        try:
                            viejo = pd.read_csv(f, dtype={'pos': str})
                            res = pd.concat([viejo[~viejo.pos.isin(res.pos)], res]).sort_values('pos')
                        except Exception:  # noqa: BLE001  a damaged summary is written again
                            pass
                    res.to_csv(f, index=False)
                if f_rehacer.exists():                       # done: no longer pending
                    resto = [x for x in f_rehacer.read_text().split() if x != p]
                    f_rehacer.write_text(' '.join(resto))
        else:
            print('Stacks already done.', flush=True)
    BF = bf_hechos()
    if not BF:
        if est.d['errores']:
            raise ErrorPipeline('No position could be made (see the errors above).', est.d['errores'][0]['consejo'])
        raise ErrorPipeline('There are no stacks yet.', 'Tick step "1. Aligned stacks" and press Start.')

    def por_posicion(nombre, hacer):
        lista = list(BF.items())
        for i, (p, r) in enumerate(lista):
            paso(nombre, i, len(lista), p)
            t0 = time.time()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if hacer(p, r, p in forzar.get(nombre, [])):
                        print(f'   {p}: {time.time() - t0:.0f} s', flush=True)
            except Exception as e:  # noqa: BLE001
                fallo(nombre, p, e); continue
            hecho_forzado(nombre, p)

    # 2. channels
    if pasos['canales']:
        def h(p, r, forzado=False):
            ce = canales / f"{r.stem.replace('-BF', '')}_canales_BF.tif"
            if ce.exists() and ce.stat().st_mtime > r.stat().st_mtime and not (rehacer or forzado):
                return False
            CE.canales_enderezados(r); return True
        por_posicion('canales', h)

    # 3. cells and lineage
    if pasos['celulas']:
        modelo = None
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            import joblib
            modelo = joblib.load(DC.MODELO); print('onnxruntime is missing: using the tree-based detector', flush=True)
        dc = Path(DC.__file__).parent
        t_prog = max((dc / f).stat().st_mtime for f in ('detectar_celulas.py', 'linaje.py', 'modelos/detector_centros.onnx')
                     if (dc / f).exists())

        def h(p, r, forzado=False):
            img = canales / f"{r.stem.replace('-BF', '')}_canales_BF.tif"
            if not img.exists():
                print(f'{p}: straightened channels missing (step 2)', flush=True); return False
            lin = img.with_name(img.stem + '_linaje.csv'); zp = img.with_name(img.stem + '_cajas.zip')
            t_cajas = zp.stat().st_mtime if zp.exists() else 0
            if lin.exists() and lin.stat().st_mtime > max(img.stat().st_mtime, t_prog, t_cajas) and not (rehacer or forzado):
                return False
            DC.predecir(img, modelo); return True
        por_posicion('celulas', h)

    # 4. stacks with boxes
    if pasos['cajas']:
        def h(p, r, forzado=False):
            dest = linaje / f'{r.stem}_linaje.tif'
            lin = canales / f"{r.stem.replace('-BF', '')}_canales_BF_linaje.csv"
            if not lin.exists() or (dest.exists() and dest.stat().st_mtime > max(lin.stat().st_mtime,
                                                                                  Path(SL.__file__).stat().st_mtime) and not (rehacer or forzado)):
                return False
            SL.stack_linaje(r, canales=canales, salida=linaje); return True
        por_posicion('cajas', h)

    # 5. summary (all cells of all positions)
    if pasos['resumen']:
        paso('resumen')
        Ks = []
        for p, r in BF.items():
            f = canales / f"{r.stem.replace('-BF', '')}_canales_BF_linaje_ciclos.csv"
            if f.exists():
                try:
                    Ks.append(pd.read_csv(f).assign(pos=p))
                except Exception as e:  # noqa: BLE001
                    fallo('resumen', p, e)
        if Ks:
            try:
                pd.concat(Ks).to_csv(stacks / 'linaje_ciclos_todas.csv', index=False)
                print(f'All cells of all positions: {stacks / "linaje_ciclos_todas.csv"}', flush=True)
            except Exception as e:  # noqa: BLE001
                fallo('resumen', '', e)

    # 6. Excel
    if pasos['excel']:
        def h(p, r, forzado=False):
            base = r.stem.replace('-BF', '')
            lin = canales / f'{base}_canales_BF_linaje.csv'; dest = stacks / 'Excel' / f'{base}_longitud_madres.xlsx'
            if not lin.exists() or (dest.exists() and dest.stat().st_mtime > lin.stat().st_mtime and not (rehacer or forzado)):
                return False
            EM.excel_madres(r, canales=canales); return True
        por_posicion('excel', h)

    # 7. fluorescence
    if pasos['fluorescencia']:
        def h(p, r, forzado=False):
            base = r.stem.replace('-BF', ''); lin = canales / f'{base}_canales_BF_linaje.csv'; hecho = False
            for f in fluos:
                st = r.with_name(f'{base}-{f}.tif'); dest = canales / f'{base}_canales_BF_linaje_{f}.csv'
                if not st.exists() or not lin.exists():
                    continue
                if dest.exists() and dest.stat().st_mtime > lin.stat().st_mtime and not (rehacer or forzado):
                    continue
                FL.fluorescencia_linaje(r, fluo=f, canales=canales); hecho = True
            return hecho
        por_posicion('fluorescencia', h)
    return est


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    try:
        cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f'The settings file {sys.argv[1]} cannot be read ({type(e).__name__}: {e}).')
    if not cfg.get('carpeta_imagenes'):
        raise SystemExit('The settings file has no "carpeta_imagenes" (the folder with the images).')
    stacks = Path(cfg['carpeta_imagenes']).expanduser().resolve().parent / 'Stacks'
    est = None
    try:
        est = Estado(stacks / 'interfaz')
    except Exception as e:  # noqa: BLE001
        que, consejo = explicar(e)
        print(f'ERROR: the results folder {stacks} cannot be written: {que}\n   What to do: {consejo}', flush=True)
        raise SystemExit(1)
    try:
        ejecutar(cfg, est)
        n = len(est.d['errores'])
        if n:
            pos = sorted({x['pos'] for x in est.d['errores'] if x['pos']})
            est.poner(estado='terminado con errores', fin=time.time(),
                      mensaje=f'Finished with {n} error{"s" if n > 1 else ""}' + (f' (positions {", ".join(pos)})' if pos else ''))
            print(f'\nFINISHED WITH {n} ERROR{"S" if n > 1 else ""}: ' + '; '.join(
                f"{x['nombre_paso']}{' ' + x['pos'] if x['pos'] else ''}: {x['que']}" for x in est.d['errores']), flush=True)
        else:
            est.poner(estado='terminado', fin=time.time(), mensaje='Finished')
            print('\nFINISHED', flush=True)
    except Parada:
        print('\nStopped by the user.', flush=True)
        est.poner(estado='parado', mensaje='Stopped by the user', fin=time.time())
    except BaseException as e:  # noqa: B902
        que, consejo = explicar(e)
        if not isinstance(e, ErrorPipeline) and type(e).__name__ != 'ErrorPipeline':
            print(f'\n--- technical details ({type(e).__name__}) ---', flush=True); traceback.print_exc()
        sys.stdout.flush()
        print(f'\nSTOPPED BY AN ERROR: {que}\n   What to do: {consejo}', flush=True)
        est.d['errores'].append(dict(paso=est.d.get('paso', ''), nombre_paso=est.d.get('nombre_paso', ''),
                                     pos=est.d.get('pos', ''), que=que, consejo=consejo, tipo=type(e).__name__,
                                     hora=time.time(), grave=True))
        est.poner(estado='error', mensaje=que, consejo=consejo, fin=time.time())
        raise SystemExit(1)


if __name__ == '__main__':
    main()
