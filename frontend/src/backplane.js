// Hairline adapter for the existing shared kernel.
export let board;
function hairline(config) { board = config }
const {Cam,fit,proj,facing,mk,solid,put,prism,rings,rrect,ringAt,poly,open,seg,
  disposer,register,pointer,tween,tset,tval,tdone}=HL

// One board, one host. Connections represent logical paths, not physical buses.
const layout = [
  ['Console',25,26,31,24,6], ['FastAPI',76,26,31,26,10],
  ['Supervisor',137,26,35,27,9], ['Command spool',25,77,31,26,10],
  ['TorchElastic',137,77,33,26,8], ['Workers',80,77,49,32,12],
  ['Checkpoints',126,124,40,25,13], ['Observability',43,124,44,23,6]
]
const links = [
  [0,1], [1,2], [1,3,[51,26],[51,57],[25,57]], [2,4], [4,5], [3,5],
  [5,6,[93,77],[93,124]], [5,7,[68,77],[68,124]],
  [2,7,[163,26],[163,141],[43,141]], [7,1,[43,101],[47,101],[47,62],[61,62],[61,26]]
]
function mount({stage,svg,read},value) {
  const bag=disposer(), C=Cam(45,.67,1.51)
  fit(C,[[0,0,18],[174,0,0],[0,150,0],[174,150,0]],200,162)
  const P=proj(C), front=facing(C)
  function line(g,d,cls='nf') {return mk('path',{d,class:cls},g)}
  function block(g,x,y,w,h,z,top,r=3){
    const b=solid(g)
    put(b,prism(P,front,...rings(x-w/2,y-h/2,x+w/2,y+h/2,r,.8),z,top))
    return b
  }
  function etch(g,x,y,w,h,z,r=1,cls='nf'){
    line(g,poly(ringAt(P,rrect(x-w/2,y-h/2,x+w/2,y+h/2,r,5),z)),cls)
  }
  const board=mk('g',{},svg)
  block(board,87,75,174,150,0,4,8)
  for(const x of [7,167])for(const y of [7,143]){
    etch(board,x,y,5,5,4,2.5)
    etch(board,x,y,2,2,4,1)
  }
  for(let i=0;i<14;i++)etch(board,8,99+2.8*i,6,1.3,4,.6)
  const traces=links.map(([a,b,...turns])=>{
    const points=[layout[a].slice(1,3),...turns,layout[b].slice(1,3)]
    return {a,b,paths:[-1.3,1.3].map(k=>line(board,open(points.map(([x,y])=>P(x+k,y+k,4))),'nf'))}
  })
  const parts=layout.map(([name,x,y,w,h,d],index)=>{
    const g=mk('g',{},board), top=d+4
    const shells=[]
    // Plated contacts along each component's socket.
    for(const side of [-1,1])for(let j=-3;j<=3;j++)
      etch(g,x+j*3,y+side*(h/2+1),1.4,3.6,4,.6)
    if(index===3||index===6){
      for(let i=0;i<3;i++){
        const z=4+d*i/3
        shells.push(block(g,x,y,w,h,z,z+d/3))
      }
      for(let j=-1;j<=1;j++)etch(g,x-2,y+j*4,w-13,1.6,top,.8)
      etch(g,x+w/2-5,y+4,2,2,top,1)
    }else if(index===5){
      block(g,x,y,w,h,4,7)
      for(const dx of [-11,11]){
        shells.push(block(g,x+dx,y,18,25,7,top))
        for(let j=-2;j<=2;j++)etch(g,x+dx+j*2.6,y,1.1,16,top,.5)
      }
    }else{
      shells.push(block(g,x,y,w,h,4,top))
      etch(g,x,y,w-7,h-7,top,2,'nf sil')
      if(index===0){
        for(let j=0;j<3;j++)etch(g,x-2-j*1.5,y-4+4*j,15-j*3,1.4,top,.6)
      }else if(index===7){
        line(g,open([2,3,-3,2,-4,1,-1,2,-2,1,0].map((v,i)=>P(x-15+i*3,y+v,top))))
      }else if(index===4){
        for(const dx of [-7,0,7])etch(g,x+dx,y,4,12,top,2)
      }else if(index===1){
        for(let j=-1;j<=1;j++)for(const dx of [-5,5])etch(g,x+dx,y+4*j,7,2.5,top,1)
      }else{
        for(const r of [6,3])etch(g,x,y,2*r,2*r,top,r)
      }
    }
    return {name,x,y,g,shells,index,center:P(x,y,top),lift:tween(0),last:null}
  })
  for(const part of [...parts].sort((a,b)=>a.x+a.y-b.x-b.y))board.appendChild(part.g)
  const loop=register(stage,(_,now)=>{
    let busy=false
    for(const part of parts){
      const dy=tval(part.lift,now)
      if(dy!==part.last){
        part.g.setAttribute('transform','translate(0 '+(-dy)+')')
        part.last=dy
      }
      if(!tdone(part.lift,now))busy=true
    }
    return busy
  })
  bag.add(loop.unregister)
  let active=-1
  function select(index){
    active=index
    const now=performance.now()
    const linked=new Set()
    for(const {a,b,paths} of traces){
      const near=a===index||b===index
      if(near)linked.add(a===index?b:a)
      for(const path of paths) path.classList.toggle('hi',near)
    }
    for(const part of parts){
      const i=part.index
      for(const b of part.shells)b.sil.classList.toggle('hi',i===(index<0?5:index))
      tset(part.lift,i===index?value:linked.has(i)?value*.22:0,now,linked.has(i)?45:0)
    }
    read.textContent=parts[index]?.name??'rest'
    loop.wake()
  }
  function hit([x,y]){
    let best=32,index=-1
    for(const part of parts){
      const [cx,cy]=part.center, distance=Math.hypot(x-cx,(y-cy)*1.25)
      if(distance<best){best=distance;index=part.index}
    }
    return index
  }
  bag.add(pointer(stage,{move:p=>select(hit(p)),down:p=>select(hit(p)),leave:()=>select(-1)}))
  bag.add(()=>svg.replaceChildren())
  select(-1)
  return {select,set:v=>{value=v;select(active)},destroy:bag.dispose}
}
hairline({
 name:'backplane',means:'Explore the control and recovery paths on one training host. Point to a component to lift it and trace its connections.',
 rules:[1,2,3,4,6,7,8,9,10],range:[6,12,17],
 tour:[[180,79],[207,151],[197,210],null],mount
})
