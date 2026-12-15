const pptxgen = require("pptxgenjs");
const p = new pptxgen();
p.layout = "LAYOUT_WIDE";            // 13.33 x 7.5
p.author = "Projet Point Clouds + KD";
p.title = "KD & Robustesse au sous-echantillonnage";

// ---- palette (medical teal / navy) ----
const DARK="08293A", NAVY="0B3C5D", TEAL="1C7293", CYAN="2EC4B6",
      CORAL="E76F51", INK="16323D", MUTE="6B7B84", WHITE="FFFFFF",
      TINT="EAF3F3", TINT2="F2F6F7";
const HF="Cambria", BF="Calibri";
const W=13.33, H=7.5;

// ---- helpers ----
function dotMotif(s, x, y, spread, n, color, maxR){
  for(let i=0;i<n;i++){
    const r = (0.04 + Math.random()*maxR);
    s.addShape(p.ShapeType.ellipse, {x:x+Math.random()*spread, y:y+Math.random()*spread,
      w:r, h:r, fill:{color:color, transparency:20+Math.random()*50}, line:{type:"none"}});
  }
}
function title(s, t){
  s.addText(t, {x:0.6,y:0.42,w:12.1,h:0.9,fontFace:HF,fontSize:32,bold:true,color:NAVY,isTextBox:true,margin:0});
}
function card(s,x,y,w,h,fill){
  s.addShape(p.ShapeType.roundRect,{x,y,w,h,rectRadius:0.09,fill:{color:fill},line:{type:"none"},
    shadow:{type:"outer",color:"9AAEB5",blur:7,offset:2,angle:90,opacity:0.35}});
}
function numCircle(s,x,y,d,num,color){
  s.addShape(p.ShapeType.ellipse,{x,y,w:d,h:d,fill:{color:color},line:{type:"none"}});
  s.addText(String(num),{x,y,w:d,h:d,align:"center",valign:"middle",fontFace:HF,fontSize:18,bold:true,color:WHITE,isTextBox:true,margin:0});
}

// ============== S1 TITLE ==============
let s = p.addSlide(); s.background={color:DARK};
dotMotif(s, 9.7, 0.4, 3.2, 26, CYAN, 0.26);
s.addText("Projet complet — résultats finaux",{x:0.7,y:1.35,w:8,h:0.4,fontFace:BF,fontSize:14,bold:true,color:CYAN,
  isTextBox:true,margin:0,charSpacing:2});
s.addText("Distillation de connaissances &\nrobustesse au sous-échantillonnage",
  {x:0.7,y:1.85,w:11.4,h:2.0,fontFace:HF,fontSize:40,bold:true,color:WHITE,isTextBox:true,margin:0,lineSpacingMultiple:1.02});
s.addText("Nuages de points appliqués à l'imagerie médicale — classification de nodules (NoduleMNIST3D)",
  {x:0.7,y:4.0,w:11.0,h:0.7,fontFace:BF,fontSize:18,color:"CFE2E6",isTextBox:true,margin:0});
s.addText("PointNet (teacher / student)  ·  Knowledge Distillation  ·  5 seeds · tests appariés",
  {x:0.7,y:5.1,w:11,h:0.5,fontFace:BF,fontSize:14,color:"9FC2C8",isTextBox:true,margin:0});
s.addNotes("Projet autour des nuages de points en imagerie médicale, focus distillation de connaissances. Sujet imposé: robustesse au sous-échantillonnage pour la classification. Ce deck couvre le projet complet: données, baselines, distillation (variantes, teacher robuste, teacher CNN 3D), puis une vérification qui a changé nos conclusions et une recette améliorée.");

// ============== S2 RQ & Hypothesis ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Question de recherche");
card(s,0.6,1.6,12.1,1.85,TINT);
s.addText("Q",{x:0.95,y:1.95,w:1.0,h:1.0,align:"center",valign:"middle",fontFace:HF,fontSize:30,bold:true,color:WHITE,
  fill:{color:TEAL},isTextBox:true,margin:0,shape:p.ShapeType.ellipse});
s.addText([{text:"La distillation d'un teacher entraîné sur des nuages ",options:{}},
  {text:"denses",options:{bold:true,color:TEAL}},
  {text:" permet-elle à un student léger d'être plus ",options:{}},
  {text:"robuste au sous-échantillonnage",options:{bold:true,color:TEAL}},
  {text:" des points à l'inférence, pour la classification de nodules pulmonaires ?",options:{}}],
  {x:2.25,y:1.72,w:10.1,h:1.6,fontFace:BF,fontSize:20,color:INK,valign:"middle",isTextBox:true,margin:0,lineSpacingMultiple:1.08});
card(s,0.6,3.75,12.1,1.7,TINT2);
s.addText("H1",{x:0.95,y:4.05,w:1.0,h:1.0,align:"center",valign:"middle",fontFace:HF,fontSize:26,bold:true,color:WHITE,
  fill:{color:CORAL},isTextBox:true,margin:0,shape:p.ShapeType.ellipse});
s.addText([{text:"Hypothèse.  ",options:{bold:true,color:CORAL}},
  {text:"Un student ",options:{}},{text:"distillé",options:{bold:true}},
  {text:" se dégrade plus gracieusement quand on retire des points en test qu'un student entraîné ",options:{}},
  {text:"from scratch",options:{italic:true}},{text:" (cross-entropy seule), à capacité égale.",options:{}}],
  {x:2.25,y:3.87,w:10.1,h:1.46,fontFace:BF,fontSize:18,color:INK,valign:"middle",isTextBox:true,margin:0,lineSpacingMultiple:1.08});
s.addText("Condition imposée : données médicales · dataset & architectures libres (à justifier).",
  {x:0.6,y:5.7,w:12.1,h:0.4,fontFace:BF,fontSize:13,italic:true,color:MUTE,isTextBox:true,margin:0});
s.addNotes("La question porte sur un bénéfice précis de la KD: non pas la précision brute, mais la robustesse quand le nuage de points devient parcimonieux. H1 compare student distillé vs student from scratch.");

// ============== S3 Dataset ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Données — NoduleMNIST3D (MedMNIST v2)");
const stats=[["1 633","volumes CT (1158/165/310)"],["28³","voxels par volume"],["~25 %","nodules malins (déséquilibré)"],["binaire","bénin vs malin"]];
let sx=0.6; const sw=2.95, gap=0.18;
stats.forEach((st,i)=>{ const x=sx+i*(sw+gap); card(s,x,1.65,sw,1.5,i%2?TINT2:TINT);
  s.addText(st[0],{x:x,y:1.8,w:sw,h:0.8,align:"center",fontFace:HF,fontSize:34,bold:true,color:i%2?CORAL:TEAL,isTextBox:true,margin:0});
  s.addText(st[1],{x:x+0.15,y:2.6,w:sw-0.3,h:0.5,align:"center",fontFace:BF,fontSize:12.5,color:MUTE,isTextBox:true,margin:0});});
s.addText("Pourquoi ce jeu de données",{x:0.6,y:3.5,w:11,h:0.4,fontFace:HF,fontSize:18,bold:true,color:NAVY,isTextBox:true,margin:0});
const why=["Médical & public (condition imposée), licence ouverte",
  "Léger → budget laptop-GPU : on peut entraîner teacher + student + variantes KD",
  "Convertible en nuages de points : échantillonnage de voxels pondéré par l'intensité → (x, y, z, intensité)",
  "Idéal pour le sous-échantillonnage : nuage dense 1024 pts, puis on retire des points au test"];
s.addText(why.map((t,i)=>({text:t,options:{bullet:{code:"2022",indent:18},breakLine:true,paraSpaceAfter:7}})),
  {x:0.7,y:4.0,w:12.0,h:2.6,fontFace:BF,fontSize:15.5,color:INK,isTextBox:true,margin:0});
s.addNotes("NoduleMNIST3D: petit, public, médical. On le transforme en nuages de points. Déséquilibre ~1:4 → on rapporte AUC et balanced-accuracy, pas l'accuracy brute, et on pondère la loss.");

// ============== S4 Volumes -> clouds ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Des volumes CT aux nuages de points");
const steps=[["Volume 28³","intensités CT (0–255)"],["Échantillonnage","voxels pondérés par l'intensité"],
  ["Nuage dense","1024 pts · (x, y, z, I)"],["Sous-échantillonnage","on garde N points au test"]];
const cw=2.9, cgap=0.25; let cx0=0.6;
steps.forEach((st,i)=>{ const x=cx0+i*(cw+cgap); card(s,x,1.9,cw,2.5,TINT2);
  numCircle(s,x+cw/2-0.33,2.15,0.66,i+1,i<3?TEAL:CORAL);
  s.addText(st[0],{x:x+0.1,y:3.0,w:cw-0.2,h:0.5,align:"center",fontFace:HF,fontSize:17,bold:true,color:NAVY,isTextBox:true,margin:0});
  s.addText(st[1],{x:x+0.15,y:3.5,w:cw-0.3,h:0.8,align:"center",fontFace:BF,fontSize:13,color:MUTE,isTextBox:true,margin:0});
  if(i<3) s.addText("→",{x:x+cw-0.02,y:2.9,w:0.3,h:0.6,align:"center",valign:"middle",fontFace:BF,fontSize:26,bold:true,color:CYAN,isTextBox:true,margin:0});});
s.addImage({path:"assets/pointcloud_subsampling.png",x:2.55,y:4.5,w:8.2,h:2.25});
s.addText("Coordonnées centrées et mises à l'échelle (boule unité, nuage par nuage), intensité en 4ᵉ canal.",
  {x:0.6,y:6.8,w:12.1,h:0.45,align:"center",fontFace:BF,fontSize:14,italic:true,color:MUTE,isTextBox:true,margin:0});
s.addNotes("Pipeline de conversion. On échantillonne les voxels pondérés par l'intensité pour concentrer les points sur la structure du nodule. Le protocole de robustesse retire ensuite des points d'un nuage dense fixe.");

// ============== S5 Architectures ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Architectures — PointNet (teacher / student)");
function archCard(x,color,name,params,emb,role){
  card(s,x,1.7,5.9,2.9,TINT);
  s.addShape(p.ShapeType.roundRect,{x:x,y:1.7,w:5.9,h:0.75,rectRadius:0.09,fill:{color:color},line:{type:"none"}});
  s.addText(name,{x:x+0.3,y:1.7,w:5.3,h:0.75,valign:"middle",fontFace:HF,fontSize:20,bold:true,color:WHITE,isTextBox:true,margin:0});
  s.addText(params,{x:x+0.3,y:2.65,w:5.3,h:0.9,fontFace:HF,fontSize:40,bold:true,color:color,isTextBox:true,margin:0});
  s.addText(role,{x:x+0.3,y:3.6,w:5.3,h:0.9,fontFace:BF,fontSize:14,color:INK,isTextBox:true,margin:0,lineSpacingMultiple:1.05});
}
archCard(0.6,TEAL,"Teacher","0.8 M params","1024","emb 1024 · haute capacité ·\nentraîné sur nuages denses");
archCard(6.83,CORAL,"Student","54 k params","256","emb 256 · ~15× plus léger ·\nle modèle qu'on veut rendre robuste");
s.addText([{text:"Pourquoi PointNet : ",options:{bold:true,color:NAVY}},
  {text:"classifieur canonique, invariant par permutation ; son max-pooling global unique rend la robustesse au sous-échantillonnage facile à analyser ; assez léger pour teacher + student + variantes KD. (DGCNN / Point Transformer = extensions plus lourdes possibles.)",options:{}}],
  {x:0.6,y:4.85,w:12.1,h:1.6,fontFace:BF,fontSize:15,color:INK,isTextBox:true,margin:0,lineSpacingMultiple:1.08});
s.addNotes("PointNet pour teacher et student, largeur scalable. Le choix est justifié par la simplicité, l'invariance par permutation, et surtout le max-pool global qui rend l'analyse de robustesse limpide.");

// ============== S6 Protocol ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Protocole — robustesse au sous-échantillonnage");
const prot=["Test : garder N points aléatoires, N ∈ {1024, 512, … , 16} ; AUC moyennée sur 5 tirages",
  "Chaque configuration entraînée sur 5 seeds → moyenne ± écart-type, IC 95 % bootstrap",
  "Comparaisons appariées (même seed = même teacher) : Δ AUC, t-test, seeds gagnées",
  "(T, α) choisis sur la validation uniquement ; même règle de sélection pour toutes les variantes",
  "Vérification finale : bootstrap sur les 310 nodules de test (les seeds partagent les mêmes patients)"];
prot.forEach((t,i)=>{ const y=1.6+i*0.86; numCircle(s,0.7,y,0.6,i+1,NAVY);
  s.addText(t,{x:1.5,y:y,w:7.4,h:0.6,valign:"middle",fontFace:BF,fontSize:15,color:INK,isTextBox:true,margin:0});});
const vx=[9.4,10.7,12.0], vn=[40,16,5], vlab=["1024","128","16"];
vx.forEach((x,i)=>{ card(s,x-0.15,2.2,1.15,1.15,TINT2); dotMotif(s,x-0.05,2.3,0.9,vn[i],TEAL,0.09);
  s.addText(vlab[i]+" pts",{x:x-0.25,y:3.42,w:1.35,h:0.35,align:"center",fontFace:BF,fontSize:12,bold:true,color:MUTE,isTextBox:true,margin:0});});
s.addText("← de plus en plus parcimonieux",{x:9.2,y:3.9,w:3.4,h:0.4,align:"center",fontFace:BF,fontSize:12,italic:true,color:CORAL,isTextBox:true,margin:0});
s.addText("Pourquoi : sur 310 nodules de test, l'écart-type entre seeds (≈ 0.02 AUC) est du même ordre que les effets recherchés.",
  {x:0.6,y:6.1,w:12.1,h:0.6,fontFace:BF,fontSize:13,italic:true,color:MUTE,isTextBox:true,margin:0});
s.addNotes("Le protocole de la première moitié a été renforcé: une seule seed ne permettait pas de conclure. 5 seeds, 5 tirages de points par densité, intervalles de confiance et tests appariés. Les hyper-paramètres de KD sont choisis sur la validation, jamais sur le test.");

const cats=["1024","512","256","128","64","32","16"];
const chartOpts=(minV,maxV)=>({x:0.6,y:1.55,w:8.1,h:5.3,showTitle:false,showLegend:true,legendPos:"b",legendFontFace:BF,legendFontSize:11,
   lineSize:3,lineDataSymbol:"circle",lineDataSymbolSize:7,
   valAxisMinVal:minV,valAxisMaxVal:maxV,valAxisMajorUnit:0.05,
   catAxisTitle:"# points à l'inférence (→ plus parcimonieux)",showCatAxisTitle:true,catAxisTitleColor:MUTE,catAxisTitleFontSize:11,catAxisTitleFontFace:BF,
   valAxisTitle:"ROC-AUC (moyenne 5 seeds)",showValAxisTitle:true,valAxisTitleColor:MUTE,valAxisTitleFontSize:11,valAxisTitleFontFace:BF,
   catAxisLabelColor:MUTE,valAxisLabelColor:MUTE,catAxisLabelFontSize:11,valAxisLabelFontSize:11,
   catAxisLabelFontFace:BF,valAxisLabelFontFace:BF,
   valGridLine:{color:"E6ECEF",size:1},catGridLine:{style:"none"}});
function insightCard(head,items){
  card(s,8.95,1.7,3.75,5.0,DARK);
  s.addText(head,{x:9.2,y:1.95,w:3.3,h:0.4,fontFace:HF,fontSize:17,bold:true,color:CYAN,isTextBox:true,margin:0});
  s.addText(items.map(t=>({text:t,options:{bullet:{code:"2022",indent:16},breakLine:true,paraSpaceAfter:11,color:"E6F2F3"}})),
    {x:9.3,y:2.5,w:3.25,h:4.0,fontFace:BF,fontSize:13,isTextBox:true,margin:0,lineSpacingMultiple:1.05});
}
const R={teacher:[0.765,0.762,0.748,0.720,0.668,0.671,0.605], teacher_aug:[0.783,0.788,0.793,0.774,0.728,0.709,0.646],
  scratch:[0.763,0.758,0.746,0.714,0.660,0.654,0.585], aug:[0.791,0.796,0.798,0.779,0.743,0.726,0.648],
  kd:[0.779,0.779,0.765,0.739,0.673,0.666,0.582], kd_robust:[0.793,0.795,0.795,0.778,0.740,0.726,0.643],
  kd_robust_rt:[0.794,0.794,0.793,0.775,0.739,0.731,0.652]};
// run_crossmodal.py (aug retrained in the same run as the control)
const CM={teacher_cnn3d:Array(7).fill(0.929), aug:[0.779,0.780,0.782,0.765,0.733,0.725,0.638],
  kd_cm:[0.802,0.793,0.782,0.744,0.685,0.661,0.587], kd_robust_cm:[0.818,0.822,0.823,0.805,0.775,0.752,0.660]};

// ============== S7 Baselines (5 seeds) ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Baselines sur 5 seeds — ce qui change");
s.addChart(p.ChartType.line,[
  {name:"Teacher (0.8M)",labels:cats,values:R.teacher},
  {name:"Student scratch (54k)",labels:cats,values:R.scratch}],
  {...chartOpts(0.55,0.85),chartColors:[TEAL,CORAL]});
insightCard("À retenir",["1ʳᵉ moitié (1 seed) : student 0.810 vs teacher 0.791. Sur 5 seeds : 0.763 vs 0.765 → égalité.",
  "Écart apparié teacher − student : +0.002 (p = 0.87) à 1024 pts.",
  "Le teacher n'est un peu meilleur qu'à ≤ 32 pts (+0.018, p = 0.04 ; +0.020 à 16 pts, p = 0.06) : un signal faible à transférer."]);
s.addNotes("Les résultats single-seed de la première moitié étaient trompeurs. Sur 5 seeds teacher et student sont à égalité à pleine densité, et le teacher n'est un peu plus robuste qu'en sparsité extrême.");

// ============== S8 Variants ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Distillation — 6 variantes, une seule boucle");
const kd=[["scratch","CE seule, nuages denses"],
  ["aug — le témoin","CE seule, student voit un nuage sous-échantillonné (N ~ log-U[16, 1024]) — sans teacher"],
  ["KD logit (Hinton)","α·CE + (1−α)·T²·KL(p_t ‖ p_s), p = softmax(z/T), teacher gelé, entrées denses"],
  ["KD robuste","teacher voit le nuage dense, student un nuage sous-échantillonné"],
  ["+ KD de features","+ alignement des vecteurs globaux g (projection 256 → 1024)"],
  ["KD robuste, teacher robuste","teacher lui-même entraîné avec sous-échantillonnage"]];
kd.forEach((k,i)=>{ const x=0.6+(i%3)*4.1, y=1.7+Math.floor(i/3)*2.35; card(s,x,y,3.9,2.1,i==1?TINT2:TINT);
  numCircle(s,x+0.25,y+0.28,0.58,i+1,i==1?CORAL:TEAL);
  s.addText(k[0],{x:x+1.0,y:y+0.27,w:2.8,h:0.6,valign:"middle",fontFace:HF,fontSize:15.5,bold:true,color:NAVY,isTextBox:true,margin:0});
  s.addText(k[1],{x:x+0.3,y:y+1.0,w:3.4,h:1.0,fontFace:BF,fontSize:12.5,color:INK,isTextBox:true,margin:0,lineSpacingMultiple:1.05});});
s.addText("Le témoin « aug » voit exactement les mêmes entrées que la KD robuste : tout écart entre les deux est attribuable au teacher.",
  {x:0.6,y:6.5,w:12.1,h:0.5,fontFace:BF,fontSize:13,italic:true,color:MUTE,isTextBox:true,margin:0});
s.addNotes("Toutes les variantes partagent le même code (src/kd.py). Le point méthodologique central: le témoin aug. Sans lui, impossible de séparer l'effet de la distillation de l'effet de l'augmentation par sous-échantillonnage. T=2, alpha=0.7 choisis sur la validation.");

// ============== S9 Results chart ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Résultats — courbes de robustesse (AUC test)");
s.addChart(p.ChartType.line,[
  {name:"Teacher dense",labels:cats,values:R.teacher},
  {name:"Scratch",labels:cats,values:R.scratch},
  {name:"KD logit",labels:cats,values:R.kd},
  {name:"Aug (témoin)",labels:cats,values:R.aug},
  {name:"KD robuste",labels:cats,values:R.kd_robust}],
  {...chartOpts(0.55,0.85),chartColors:[NAVY,"A9B6BC","8FB8C4",CORAL,CYAN]});
insightCard("À retenir",["KD robuste ≫ scratch : +0.03 → +0.08 AUC, 5/5 seeds, p ≤ 0.012.",
  "Mais aug (sans teacher) fait la même chose : les deux courbes se superposent.",
  "KD logit classique : gain faible et non significatif (p ≥ 0.08)."]);
s.addNotes("Deux groupes de courbes: les modèles entraînés sur nuages denses en bas, ceux entraînés avec sous-échantillonnage en haut. La KD robuste et le témoin aug sont indiscernables.");

// ============== S10 Decisive test ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Le test décisif — KD robuste vs témoin aug");
const st=[["+0.08","KD robuste − scratch\n(64 pts, p < 0.01, 5/5)",TEAL],["+0.08","aug − scratch\n(64 pts, p < 0.01, 5/5)",TEAL],
  ["≈ 0","KD robuste − aug\n(|Δ| ≤ 0.004, p ≥ 0.69)",CORAL],["≈ 0","+ features − KD robuste\n(non significatif)",CORAL]];
st.forEach((v,i)=>{ const x=0.6+i*(2.95+0.18); card(s,x,1.65,2.95,1.9,i%2?TINT2:TINT);
  s.addText(v[0],{x:x,y:1.8,w:2.95,h:0.8,align:"center",fontFace:HF,fontSize:34,bold:true,color:v[2],isTextBox:true,margin:0});
  s.addText(v[1],{x:x+0.15,y:2.6,w:2.65,h:0.85,align:"center",fontFace:BF,fontSize:12.5,color:MUTE,isTextBox:true,margin:0});});
s.addText("Lecture",{x:0.6,y:3.95,w:11,h:0.4,fontFace:HF,fontSize:18,bold:true,color:NAVY,isTextBox:true,margin:0});
const lec=["Lu seul, « KD robuste vs scratch » ressemble à un succès net de la distillation",
  "Le témoin montre que tout le gain vient de l'entraînement sur nuages parcimonieux, pas des cibles douces du teacher",
  "Sans ce témoin, on aurait publié un faux positif"];
s.addText(lec.map(t=>({text:t,options:{bullet:{code:"2022",indent:18},breakLine:true,paraSpaceAfter:7}})),
  {x:0.7,y:4.45,w:12.0,h:2.2,fontFace:BF,fontSize:15.5,color:INK,isTextBox:true,margin:0});
s.addNotes("C'est le résultat central. La différence appariée KD robuste moins aug est nulle à toutes les densités. La robustesse vient de l'augmentation.");

// ============== S11 Robust teacher ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Et avec un teacher robuste ?");
s.addChart(p.ChartType.line,[
  {name:"Teacher robuste (0.8M)",labels:cats,values:R.teacher_aug},
  {name:"Aug (student 54k)",labels:cats,values:R.aug},
  {name:"KD depuis teacher robuste",labels:cats,values:R.kd_robust_rt}],
  {...chartOpts(0.6,0.85),chartColors:[NAVY,CORAL,CYAN]});
insightCard("À retenir",["Le teacher entraîné avec sous-échantillonnage reste sous le student aug (0/5 seeds gagnées à 64 pts).",
  "KD depuis lui − aug ≈ 0 (p ≥ 0.45).",
  "Plus de poids au teacher (α = 0.3) dégrade le student (−0.022 à 16 pts, p = 0.02)."]);
s.addNotes("Hypothèse testée: le teacher dense n'avait pas de robustesse à transmettre. On l'a donc rendu robuste. Résultat: il reste moins bon que le petit modèle augmenté — 1158 nodules ne suffisent pas à exploiter 0.8M paramètres. La KD ne peut transférer que ce que le teacher sait de plus.");

// ============== S12 Cross-modal KD ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"KD cross-modale : un teacher qui en sait plus");
s.addChart(p.ChartType.line,[
  {name:"Teacher CNN 3D (voxels)",labels:cats,values:CM.teacher_cnn3d},
  {name:"Aug (témoin)",labels:cats,values:CM.aug},
  {name:"KD cross-modale, entrées denses",labels:cats,values:CM.kd_cm},
  {name:"KD robuste cross-modale",labels:cats,values:CM.kd_robust_cm}],
  {...chartOpts(0.55,0.95),chartColors:[NAVY,CORAL,"8FB8C4",CYAN]});
insightCard("À retenir",["Le CNN 3D voit le volume (taille, intensités) : AUC 0.929 ± 0.012, contre ≈ 0.79 pour les nuages.",
  "KD robuste cross-modale − aug : +0.04 de 1024 à 64 pts, +0.02 à 16–32 pts, 5/5 seeds, p ≤ 0.03.",
  "Mais la courbe est relevée, pas aplatie : chute 1024 → 16 pts de 0.158 contre 0.142 (p = 0.04).",
  "Sur entrées denses : +0.02 à 1024 pts, −0.05 à 64 pts."]);
s.addNotes("Test direct de l'explication: si la KD échouait parce que le teacher n'en savait pas plus, un teacher qui en sait plus doit la faire marcher. Le CNN 3D sur voxels voit la taille du nodule et tout le volume. Le student ne voit toujours que des points. Résultat: la KD robuste bat le témoin aug à toutes les densités, sur toutes les seeds. Distiller sur des nuages denses rend au contraire le student plus fragile. Attention: la KD relève la courbe mais ne la rend pas plus plate, et la slide suivante montre que ce gain se réplique mal.");

// run_checks.py (independent re-run, 5 seeds) and run_improve.py (recipe chosen on validation)
const CK={aug:[0.797,0.800,0.801,0.783,0.745,0.727,0.653], kd:[0.811,0.815,0.813,0.795,0.759,0.732,0.659],
  aug_fixed:[0.867,0.867,0.862,0.849,0.816,0.809,0.750], kd_fixed:[0.884,0.886,0.877,0.866,0.834,0.818,0.761],
  teacher:Array(7).fill(0.934)};
const IM={aug:[0.794,0.795,0.795,0.786,0.764,0.703,0.656], kd:[0.818,0.820,0.821,0.810,0.782,0.717,0.642],
  aug_imp:[0.875,0.870,0.864,0.848,0.824,0.787,0.758], kd_imp:[0.886,0.883,0.879,0.866,0.847,0.814,0.782]};
const BA={aug05:[0.52,0.55,0.62,0.70,0.65,0.52,0.50], aug_d:[0.73,0.73,0.73,0.71,0.68,0.66,0.61],
  kdf_d:[0.81,0.81,0.81,0.80,0.76,0.75,0.69]};

// ============== S13 Replication ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Le gain du teacher CNN 3D se réplique-t-il ?");
const rep=[["+0.039 / +0.023","run d'origine\n(run_crossmodal.py)",TEAL],["+0.015 / +0.007","réplication indépendante\nIC patients : [−0.000, +0.029] à 1024 pts",CORAL],
  ["+0.024 / −0.014","3ᵉ run, même recette\n(run_improve.py)",CORAL]];
s.addText("KD robuste cross-modale − aug, à 1024 pts / à 16 pts (AUC test, moyenne 5 seeds)",
  {x:0.6,y:1.45,w:12.1,h:0.4,fontFace:BF,fontSize:14,color:MUTE,isTextBox:true,margin:0});
rep.forEach((v,i)=>{ const x=0.6+i*(3.9+0.2); card(s,x,1.95,3.9,1.95,i?TINT2:TINT);
  s.addText(v[0],{x:x,y:2.1,w:3.9,h:0.8,align:"center",fontFace:HF,fontSize:30,bold:true,color:v[2],isTextBox:true,margin:0});
  s.addText(v[1],{x:x+0.15,y:2.95,w:3.6,h:0.85,align:"center",fontFace:BF,fontSize:12.5,color:MUTE,isTextBox:true,margin:0});});
s.addText("Lecture",{x:0.6,y:4.2,w:11,h:0.4,fontFace:HF,fontSize:18,bold:true,color:NAVY,isTextBox:true,margin:0});
const rl=["Les 5 seeds sont testées sur les mêmes 310 nodules : le t-test ne couvre que le hasard de l'entraînement. On ajoute un bootstrap sur les patients.",
  "Avec la recette d'origine, le teacher aide peut-être un peu à 1024 pts (+0.015 à +0.039), mais pas de façon fiable en basse densité.",
  "« +0.04 sur 5/5 seeds » n'était donc pas un résultat acquis."];
s.addText(rl.map(t=>({text:t,options:{bullet:{code:"2022",indent:18},breakLine:true,paraSpaceAfter:7}})),
  {x:0.7,y:4.7,w:12.0,h:2.3,fontFace:BF,fontSize:15,color:INK,isTextBox:true,margin:0});
s.addNotes("Avant de présenter, nous avons relancé la comparaison clé dans un run indépendant, et ajouté un bootstrap sur les nodules de test. Le gain cross-modal se réduit: +0.015 à 1024 points, +0.007 à 16, et l'intervalle sur les patients touche zéro. Sur nos trois runs de la même recette, le gain à 1024 points varie de +0.015 à +0.039.");

// ============== S14 Coordinates ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"La vraie cause : où sont les points");
s.addChart(p.ChartType.line,[
  {name:"Teacher CNN 3D (voxels)",labels:cats,values:CK.teacher},
  {name:"Aug, boule unité",labels:cats,values:CK.aug},
  {name:"KD robuste CM, boule unité",labels:cats,values:CK.kd},
  {name:"Aug, normalisation fixe",labels:cats,values:CK.aug_fixed},
  {name:"KD robuste CM, normalisation fixe",labels:cats,values:CK.kd_fixed}],
  {...chartOpts(0.6,0.95),chartColors:[NAVY,"F0A890",CORAL,"8FD3CC",TEAL]});
insightCard("À retenir",["MedMNIST : chaque nodule est dans un cube fixe de 28 mm, que le nuage remplit presque toujours.",
  "Recentrer chaque nuage sur sa moyenne efface la position par rapport au centre du nodule.",
  "Même transformation pour tous : +0.07 → +0.10 AUC, 5/5 seeds, IC patients > 0.",
  "Le teacher ajoute encore +0.017 (5/5 seeds à 1024 pts)."]);
s.addNotes("Nous pensions que la mise à l'échelle effaçait la taille du nodule. En vérifiant, c'est surtout faux: le facteur d'échelle varie de 15 pour cent seulement. Ce qui est perdu, c'est la position des points par rapport au centre du cube, là où se trouve le nodule. Une normalisation fixe, avec exactement les mêmes points, donne +0.07 à +0.10 d'AUC: c'est le plus gros effet de toute l'étude, et cela comble la moitié de l'écart avec le teacher voxel.");

// ============== S15 Search ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Une meilleure recette, choisie sur la validation");
const hdr=(t)=>({text:t,options:{bold:true,color:WHITE,fill:{color:NAVY},fontFace:HF,fontSize:14}});
const srows=[["recette de run_crossmodal.py","0.814","–"],["+ normalisation fixe","0.871","✓"],
  ["+ nouveau tirage de 1024 pts à chaque pas","0.877","✓"],["+ flips / rotations (logits du teacher pour la même vue)","0.863","✗"],
  ["+ pooling max + moyenne (même taille)","0.875","✗"],["+ teacher = moyenne des 5 CNN 3D","0.875","✗"],["+ 100 epochs au lieu de 40","0.878","✓"]];
s.addTable([[hdr("modification (cumulative)"),hdr("AUC val"),hdr("gardée")],
  ...srows.map((r,i)=>r.map((c,k)=>({text:c,options:{fontFace:BF,fontSize:14,color:k==2?(c=="✓"?TEAL:(c=="✗"?CORAL:MUTE)):INK,bold:k==2,
    fill:{color:i%2?WHITE:TINT2},align:k?"center":"left"}})))],
  {x:0.6,y:1.6,w:8.3,colW:[5.9,1.2,1.2],rowH:0.52,border:{type:"solid",pt:0.5,color:"D5E0E3"}});
insightCard("Règles",["Chaque modification est gardée seulement si l'AUC de validation monte (moyenne des 7 densités, 5 seeds).",
  "Le test n'est utilisé qu'une fois, à la fin.",
  "Écart-type entre seeds ≈ 0.005–0.01 : seule la normalisation fixe est nettement au-dessus du bruit."]);
s.addNotes("Recherche gloutonne sur la validation, jamais sur le test. Le student garde 54 mille paramètres et ne voit que des points au test. Gardé: normalisation fixe, un nouveau tirage de points à chaque pas, 100 epochs. Rejeté: flips et rotations, pooling max plus moyenne, et l'ensemble des 5 teachers. Honnêtement, seule la normalisation fixe est clairement au-dessus du bruit.");

// ============== S16 Improved results ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Recette améliorée : le teacher ralentit enfin la chute");
s.addChart(p.ChartType.line,[
  {name:"Aug, recette d'origine",labels:cats,values:IM.aug},
  {name:"KD robuste CM, recette d'origine",labels:cats,values:IM.kd},
  {name:"Aug, recette améliorée",labels:cats,values:IM.aug_imp},
  {name:"KD robuste CM, recette améliorée",labels:cats,values:IM.kd_imp}],
  {...chartOpts(0.6,0.9),chartColors:["F0A890","8FB8C4",CORAL,TEAL]});
insightCard("À retenir",["Meilleur student (54k, points seuls) : AUC 0.886 à 1024 pts, 0.782 à 16 pts (au lieu de 0.79 / 0.65).",
  "KD − aug : +0.011 à 1024 pts (n.s.), puis +0.023 à 64 pts et +0.024 à 16 pts (5/5 seeds, IC patients > 0).",
  "Chute 1024 → 16 pts : 0.104 contre 0.117 (p = 0.02, 5/5)."]);
s.addNotes("Avec la recette améliorée, le gain du teacher augmente quand on retire des points. C'est la première fois que la distillation rend le student plus robuste au sens de H1: la chute d'AUC entre 1024 et 16 points passe de 0.117 à 0.104. Avec l'ancienne recette, dans le même run, c'était l'inverse. L'effet est petit, sur 5 seeds et une seule recette: nous le présentons comme appuyé, pas établi.");

// ============== S17 Threshold ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Le seuil de décision dépend de la densité");
s.addChart(p.ChartType.line,[
  {name:"Aug, seuil 0.5",labels:cats,values:BA.aug05},
  {name:"Aug, seuil choisi sur la val pour chaque N",labels:cats,values:BA.aug_d},
  {name:"KD robuste CM fixe, seuil par N",labels:cats,values:BA.kdf_d}],
  {...chartOpts(0.45,0.85),valAxisTitle:"balanced accuracy (moyenne 5 seeds)",chartColors:["F0A890",CORAL,TEAL]});
insightCard("À retenir",["L'AUC (classement) survit au sous-échantillonnage ; le seuil 0.5, non.",
  "Aug à 1024 pts : balanced accuracy 0.52 au seuil 0.5, 0.73 avec un seuil choisi sur la validation.",
  "En déploiement : un seuil calibré pour chaque densité."]);
s.addNotes("L'AUC mesure le classement des patients, pas la décision. Au seuil 0.5, les modèles entraînés sur nuages sous-échantillonnés prédisent presque tout bénin à 1024 points, et les modèles denses font de même à basse densité. Choisir le seuil sur la validation pour chaque densité corrige le problème.");

// ============== S18 Critical analysis ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Analyse critique");
const find=[["H1 réfutée avec un teacher PointNet","Aucune KD depuis un PointNet (logits, features, teacher dense ou robuste) ne bat le témoin aug : |Δ| ≤ 0.005.",CORAL],
  ["La robustesse vient des données","Entraîner sur des nuages sous-échantillonnés (+0.04 → +0.08) et placer les points de façon cohérente (+0.06 → +0.10) : les deux gros effets.",TEAL],
  ["Un teacher qui en sait plus : petit gain, appuyé mais pas établi","CNN 3D : +0.01 → +0.02 d'AUC et une chute plus lente, seulement avec la recette améliorée. 5 seeds, une recette, plusieurs tests sans correction.",NAVY]];
find.forEach((f,i)=>{ const y=1.65+i*1.62; card(s,0.6,y,12.1,1.45,i==1?TINT2:TINT);
  s.addText((i+1),{x:0.95,y:y+0.28,w:0.9,h:0.9,align:"center",valign:"middle",fontFace:HF,fontSize:30,bold:true,color:f[2],isTextBox:true,margin:0});
  s.addText(f[0],{x:2.0,y:y+0.17,w:10.4,h:0.5,fontFace:HF,fontSize:18,bold:true,color:INK,isTextBox:true,margin:0});
  s.addText(f[1],{x:2.0,y:y+0.65,w:10.5,h:0.72,fontFace:BF,fontSize:14,color:"33474F",isTextBox:true,margin:0,lineSpacingMultiple:1.03});});
s.addNotes("Trois messages. Un: avec un teacher PointNet, la KD n'apporte rien, et c'est le témoin aug qui permet de le voir. Deux: les gros effets viennent du côté des données. Trois: un teacher qui voit le volume apporte un petit gain de robustesse, mais seulement quand l'entrée du student lui permet de l'exploiter, et nous le présentons avec prudence.");

// ============== S19 Limits & perspectives ==============
s = p.addSlide(); s.background={color:WHITE}; title(s,"Limites & perspectives");
const lp=[["Puissance statistique","310 nodules test (64 malins), 5 seeds : un effet < 0.01 d'AUC reste indétectable ; découpage par nodule, pas vérifié par patient"],
  ["Comparaisons multiples","plusieurs p ≈ 0.02–0.05 ne survivraient pas à une correction stricte"],
  ["Teacher CNN 3D à 0.93","au-dessus des baselines publiées de MedMNIST v2 (0.84–0.91) : non expliqué (les nodules de malignité 3 sont exclus)"],
  ["Perspectives","ré-optimiser T, α ; PointNet++ / DGCNN ; trous et coupes manquantes ; validation externe (LIDC-IDRI, découpage par patient)"]];
lp.forEach((k,i)=>{ const x=0.6+(i%2)*6.2, y=1.7+Math.floor(i/2)*2.35; card(s,x,y,5.9,2.05,i<3?TINT2:TINT);
  numCircle(s,x+0.3,y+0.3,0.62,i+1,i<3?CORAL:TEAL);
  s.addText(k[0],{x:x+1.1,y:y+0.32,w:4.6,h:0.6,valign:"middle",fontFace:HF,fontSize:16.5,bold:true,color:NAVY,isTextBox:true,margin:0});
  s.addText(k[1],{x:x+0.35,y:y+1.0,w:5.2,h:0.95,fontFace:BF,fontSize:13,color:INK,isTextBox:true,margin:0,lineSpacingMultiple:1.05});});
s.addNotes("Limites en corail, piste en teal. Le point le plus important pour la suite: une validation externe avec un découpage par patient.");

// ============== S20 Conclusion ==============
s = p.addSlide(); s.background={color:DARK};
dotMotif(s,0.3,4.3,3.0,22,TEAL,0.22);
s.addText("Conclusion",{x:0.7,y:0.9,w:11,h:0.9,fontFace:HF,fontSize:34,bold:true,color:WHITE,isTextBox:true,margin:0});
const concl=["Le sous-échantillonnage dégrade la classification (AUC 0.76 → 0.59 pour un student entraîné sur nuages denses).",
  "Ce qui protège : entraîner sur des nuages parcimonieux, et placer les points de façon cohérente.",
  "Depuis un teacher PointNet, la distillation n'ajoute rien : H1 réfutée, grâce au témoin aug.",
  "Depuis un CNN 3D, et avec une bonne entrée, elle ajoute un peu de robustesse (+0.01 → +0.02).",
  "Meilleur student 54k : AUC 0.886 → 0.782 de 1024 à 16 pts (au départ : 0.79 → 0.65).",
  "Leçon : vérifier, répliquer, et regarder les données avant d'accuser le modèle."];
s.addText(concl.map(t=>({text:t,options:{bullet:{code:"2022",indent:20},breakLine:true,paraSpaceAfter:11,color:"E6F2F3"}})),
  {x:0.75,y:2.0,w:11.7,h:4.2,fontFace:BF,fontSize:16.5,isTextBox:true,margin:0,lineSpacingMultiple:1.05});
s.addText("Code reproductible : src/ · run_seeds.py · run_kd.py · run_robust_teacher.py · run_crossmodal.py · run_checks.py · run_improve.py · notebook",
  {x:0.75,y:6.55,w:12,h:0.5,fontFace:BF,fontSize:12.5,color:"9FC2C8",isTextBox:true,margin:0});
s.addNotes("Un résultat négatif rigoureux, une vérification qui a corrigé nos propres conclusions, et une recette nettement meilleure. La méthode (témoin, seeds, bootstrap sur les patients, choix sur la validation) est ce qui permet de distinguer les gros effets des petits.");

p.writeFile({fileName:"KD_pointcloud_presentation.pptx"}).then(f=>console.log("wrote",f));
