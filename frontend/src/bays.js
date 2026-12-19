// Hairline figure adapter. The kernel is loaded unchanged by index.html.
export let figure;
function hairline(config){figure=config}
const { Cam, facing, fit, proj, rings, prism, put, solid, poly, rrect, seg,
  mk, pointer, disposer, register, tween, tset, tval, tdone } = HL;

function mount({ stage, svg, read }, value) {
  const bag = disposer();
  const camera = Cam(45, .5, 1.75);
  fit(camera, [[0,0,91], [0,102,0], [122,0,0], [122,102,0]], 200, 162);
  const P = proj(camera), front = facing(camera);
  function path(parent, d, cls='nf lo') {
    return mk('path', {d, class:cls}, parent);
  }
  function plate(parent, x,y,w,h,z,depth,r) {
    const part = solid(parent);
    put(part, prism(P, front, ...rings(x,y,x+w,y+h,r,1.1),z,z+depth));
    return part;
  }
  const root = mk('g',{},svg);
  for (const [x,y] of [[6,6],[116,6],[6,96],[116,96]]) {
    path(root, seg(P(x,y,0),P(x,y,86)), 'nf dash');
  }
  plate(root,0,0,122,102,0,5,6);
  for(const x of [12,110]) plate(root,x-2,6,4,90,5,3,2);
  const drawers = [1,0].map((rank,i)=>{
    const z=13+i*44;
    const g=mk('g',{},root);
    const body=plate(g,5,4,112,90,z,27,5);
    const rect=(x,y,w,h,r,plane,cls)=>path(g,
      poly(rrect(x,y,x+w,y+h,r,5).map(a=>plane(a.u,a.v))),cls);
    const face=(x,v)=>P(x,94,z+v);
    const lid=(x,y)=>P(x,y,z+27);
    const side=(y,v)=>P(117,y,z+v);
    rect(11,4,100,18,3,face,'nf');
    rect(16,10,6,6,3,face,'nf sil');
    rect(18,12,2,2,1,face,'nf');
    for(let j=0;j<13;j++)rect(30+j*3.7,8,1.3,10,.65,face,'nf');
    for(const x of [85,96]){
      rect(x,8,9,9,1,face,'nf sil');
      rect(x+2,10,5,3,1,face);
    }
    for(const y of [12,52]){
      rect(y,7,34,11,2,side,'nf');
      for(let j=0;j<8;j++)rect(y+3+j*3.7,9,1.3,7,.65,side);
    }
    rect(12,11,98,76,4,lid,'nf lo');
    for(const x of [17,105])for(const y of [16,82])rect(x,y,2,2,1,lid,'nf');
    for(let j=0;j<9;j++)rect(27,25+j*3.6,29,1.4,.7,lid,'nf lo');
    rect(73,54,27,23,2,lid,'nf');
    for(let j=0;j<5;j++)rect(78,59+j*2.7,17,1,.5,lid,'nf lo');
    return {rank,g,body,offset:tween(i?0:5),last:null};
  });
  const loop = register(stage,(_,now)=>{
    let moving=false;
    for(const item of drawers){
      const v=tval(item.offset,now);
      if(v!==item.last){
        item.g.setAttribute('transform','translate('+(-1.237*v)+' '+(.619*v)+')');
        item.last=v;
      }
      if(!tdone(item.offset,now))moving=true;
    }
    return moving;
  });
  bag.add(loop.unregister);
  let active=-1;
  function select(rank) {
    active=rank;
    const now=performance.now();
    for(const item of drawers){
      const chosen=item.rank===rank;
      tset(item.offset,chosen?value:item.rank===1?5:0,now,chosen?0:40);
      item.body.sil.classList.toggle('hi',chosen||(rank<0&&item.rank===0));
    }
    read.textContent=rank<0?'rest':'rank '+rank;
    loop.wake();
  }
  function hit([x,y]){
    if(x<70||x>330||y<39||y>280)return -1;
    return y<172+.3*(x-190)?0:1;
  }
  bag.add(pointer(stage,{move:p=>select(hit(p)),down:p=>select(hit(p)),leave:()=>select(-1)}));
  bag.add(()=>svg.replaceChildren());
  select(-1);
  return {set:v=>{value=v;select(active);}, destroy:bag.dispose,select};
}
hairline({
  name:'bays',
  means:'Two worker bays share a chassis. Point to a tray to pull it forward.',
  rules:[1,4,7,8,9],
  range:[12,21,31],
  tour:[[175,215],[195,120],null],
  mount,
});
