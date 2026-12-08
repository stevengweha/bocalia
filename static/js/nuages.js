// Libellés plus une description minimale.
const CLASSES = {
  "cirriform clouds":       {fr:"Cirrus",                en:"Cirriform clouds",        d:"Nuages fins et filamenteux, très hauts dans le ciel. Ils annoncent souvent un changement de temps."},
  "clear sky":              {fr:"Ciel dégagé",           en:"Clear sky",               d:"Aucun nuage notable dans l’image."},
  "cumulonimbus clouds":    {fr:"Cumulonimbus",          en:"Cumulonimbus clouds",     d:"Nuages d’orage, très hauts et sombres à la base. Ils peuvent apporter averses, grêle et rafales."},
  "cumulus clouds":         {fr:"Cumulus",               en:"Cumulus clouds",          d:"Nuages blancs et bombés à base plate, typiques du beau temps."},
  "high cumuliform clouds": {fr:"Cumulus de haute altitude", en:"High cumuliform clouds", d:"Petits nuages en grains ou en moutons à haute altitude (type altocumulus)."},
  "stratiform clouds":      {fr:"Stratus",               en:"Stratiform clouds",       d:"Nappe grise et uniforme qui couvre le ciel. Elle donne souvent un temps couvert, parfois de la bruine."},
  "stratocumulus clouds":   {fr:"Stratocumulus",         en:"Stratocumulus clouds",    d:"Nappe de gros rouleaux ou de plaques grises et blanches, avec des trouées."}
};
const ENDPOINT = "/predict/";
const MAX_SIDE = 1024;          // réduit la photo avant envoi (rapide sur mobile)
const LOW_CONF = 0.5;

const $ = id => document.getElementById(id);
const stage=$("stage"), preview=$("preview"), fileGallery=$("fileGallery"), fileCamera=$("fileCamera");
const resetBtn=$("reset"), empty=$("empty"), out=$("out"), errBox=$("err");
let currentUrl=null, controller=null;

$("pick").onclick  = () => fileGallery.click();
$("shoot").onclick = () => fileCamera.click();
fileGallery.onchange = fileCamera.onchange = e => handle(e.target.files[0]);
resetBtn.onclick = clearAll;

// Glisser-déposer
["dragenter","dragover"].forEach(t=>stage.addEventListener(t,e=>{e.preventDefault();stage.classList.add("drag")}));
["dragleave","drop"].forEach(t=>stage.addEventListener(t,e=>{e.preventDefault();stage.classList.remove("drag")}));
stage.addEventListener("drop", e => handle(e.dataTransfer.files[0]));
// Coller depuis le presse-papiers
document.addEventListener("paste", e => {
  const f=[...(e.clipboardData?.files||[])].find(f=>f.type.startsWith("image/"));
  if(f) handle(f);
});

function clearAll(){
  controller?.abort();
  if(currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl=null; preview.removeAttribute("src");
  stage.classList.remove("has-img","loading");
  resetBtn.hidden=true; out.hidden=true; errBox.hidden=true; empty.hidden=false;
  fileGallery.value=fileCamera.value="";
}

async function handle(file){
  if(!file) return;
  if(!file.type.startsWith("image/")){ return showError("Ce fichier n’est pas une image.","Choisissez une photo JPG, PNG ou WebP."); }
  if(currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl=URL.createObjectURL(file);
  preview.src=currentUrl;
  stage.classList.add("has-img","loading");
  resetBtn.hidden=false; out.hidden=true; errBox.hidden=true; empty.hidden=true;

  controller?.abort();
  controller=new AbortController();
  const timer=setTimeout(()=>controller.abort("timeout"),30000);
  try{
    const blob=await shrink(file);
    const fd=new FormData();
    fd.append("file",blob,"photo.jpg");
    const res=await fetch(ENDPOINT,{method:"POST",body:fd,signal:controller.signal});
    const data=await res.json().catch(()=>({}));
    if(!res.ok) throw new Error(data.error||("Erreur serveur ("+res.status+")"));
    show(data);
  }catch(err){
    if(err.name==="AbortError" && controller.signal.reason!=="timeout") return; // annulé volontairement
    const timeout = err.name==="AbortError";
    showError(timeout?"L’analyse prend trop de temps.":"L’analyse a échoué.",
      timeout?"Vérifiez votre connexion et réessayez.":(err.message||"Réessayez dans un instant."));
  }finally{
    clearTimeout(timer);
    stage.classList.remove("loading");
  }
}

// Redimensionne côté navigateur. Si le format n'est pas lisible (ex. HEIC), on envoie l'original.
async function shrink(file){
  try{
    const bmp=await createImageBitmap(file);
    const k=Math.min(1,MAX_SIDE/Math.max(bmp.width,bmp.height));
    const c=document.createElement("canvas");
    c.width=Math.round(bmp.width*k); c.height=Math.round(bmp.height*k);
    c.getContext("2d").drawImage(bmp,0,0,c.width,c.height);
    return await new Promise(r=>c.toBlob(b=>r(b||file),"image/jpeg",0.9));
  }catch{ return file; }
}

function show(data){
  const info=CLASSES[data.prediction]||{fr:data.prediction,en:"",d:""};
  const pct=Math.round((data.confidence||0)*100);
  $("name").textContent=info.fr;
  $("altName").textContent=info.en;
  $("desc").textContent=info.d;
  $("bar").style.width=pct+"%";
  $("conf").textContent=pct+" %";
  $("meterBox").setAttribute("aria-valuenow",pct);
  $("warn").hidden=(data.confidence>=LOW_CONF);

  const alts=$("alts"); alts.innerHTML="";
  if(Array.isArray(data.top) && data.top.length>1){
    data.top.slice(1,3).forEach(t=>{
      const li=document.createElement("li");
      const n=document.createElement("span"); n.textContent=(CLASSES[t.label]?.fr)||t.label;
      const p=document.createElement("span"); p.textContent=Math.round(t.confidence*100)+" %";
      const m=document.createElement("div"); m.className="meter";
      const b=document.createElement("span"); b.style.width=Math.round(t.confidence*100)+"%"; m.appendChild(b);
      li.append(n,p,m); alts.appendChild(li);
    });
    alts.hidden=false;
  } else alts.hidden=true;

  out.hidden=false; errBox.hidden=true; empty.hidden=true;
}

function showError(title,detail){
  errBox.innerHTML=""; errBox.append(title);
  if(detail){const s=document.createElement("small"); s.textContent=detail; errBox.appendChild(s);}
  errBox.hidden=false; out.hidden=true; empty.hidden=true;
}
