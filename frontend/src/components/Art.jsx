// The icons and ribbon are bundled vectors. No external font or image service.
const strokes = {
  panel: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2M9 4v16",
  compose: "M12 4H6a3 3 0 0 0-3 3v11a3 3 0 0 0 3 3h11a3 3 0 0 0 3-3v-6M16 5l3 3m-9.9 6.9 3.3-.6 8.3-8.4a2.2 2.2 0 0 0-3.1-3.1L9.2 11.1l-.6 3.8Z",
  plus: "M5 12h14M12 5v14", close:"M6 6l12 12M6 18 18 6", send:"M12 20V4m-7 7 7-7 7 7",
  search:"M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Zm-2 5.5 5 5",
  docs:"M3 7V5a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Zm0 2h18",
  book:"M12 6C9 4 6 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-4-1-7-1-10 1Zm0 0v14",
  chart:"M3 3v15q0 3 3 3h15M8 16v-5m5 5V4m5 12V8",
  sun:"M16.5 12a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  moon:"M20.7 14.7A9 9 0 0 1 9.3 3.3a9 9 0 1 0 11.4 11.4Z",
  down:"m6 9 6 6 6-6", check:"m4 12 5 5L20 6",
  bookmark:"M6 5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v16l-6-4-6 4Z",
  file:"M5 5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2ZM13 3v6h6M9 13h6m-6 4h4",
  chat:"M21 12c0 5-4 9-9 9q-2.6 0-4.5-1.2L3 21l1.2-4.5A9 9 0 1 1 21 12Z",
  calc:"M5 5q0-3 3-3h8q3 0 3 3v14q0 3-3 3H8q-3 0-3-3ZM9 7h6M9 12h.1m3 0h.1m3 0h.1M9 16h.1m3 0h.1m3 0h.1",
  stack:"m12 3 10 5-10 5L2 8Zm-10 9 10 5 10-5M2 16l10 5 10-5",
  idea:"M9 17c0-4-4-4-4-9a7 7 0 0 1 14 0c0 5-4 5-4 9Zm1 4h4",
  compare:"M3 7h17l-4-4m4 14H3l4 4",
  spark:"M11 3q1 8 9 9-8 1-9 9-1-8-9-9 8-1 9-9ZM19 2v5m-2.5-2.5h5",
  math:"M3 20q4 4 6-5l2-8q1-6 6-4M6 10h9m-2 5 6 6m-6 0 6-6",
  cpu:"M5 5h14v14H5Zm4 4h6v6H9Zm0-7v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  copy:"M10 8h9q2 0 2 2v9q0 2-2 2h-9q-2 0-2-2v-9q0-2 2-2ZM15 5q0-2-2-2H5Q3 3 3 5v8q0 2 2 2",
  up:"M7 10H3v11h4Zm0 0c2-1 5-5 5-8 4 0 4 3 3 7h4q3 0 2 4l-1.5 6q-.5 2-3 2H7",
  trash:"M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
  upload:"M5 15v5h14v-5m-7 0V3m-5 5 5-5 5 5",
  retry:"M4 11a8 8 0 1 1 2 7M4 5v6h6",
};
export function Icon({name, size=18, ...props}) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>
    {name==="more" ? [5,12,19].map(x=><circle key={x} cx={x} cy="12" r=".9" fill="currentColor"/>) :
      <path d={strokes[name==="dislike" ? "up" : name]} transform={name==="dislike" ? "rotate(180 12 12)" : undefined}/>}
  </svg>;
}

export function Ribbon(){
  return <svg className="ribbon" viewBox="0 0 284 100" aria-hidden="true">
    <defs>
      <linearGradient id="spectrum">
        <stop stopColor="#57baf9"/><stop offset=".27" stopColor="#5274ff"/>
        <stop offset=".55" stopColor="#7553f6"/><stop offset=".78" stopColor="#a05cf7"/>
        <stop offset="1" stopColor="#fa94c3"/>
      </linearGradient>
    </defs>
    <g fill="none" strokeWidth="1.05" stroke="url(#spectrum)" strokeLinecap="round">
      {Array.from({length:36},(_,i)=>{
        const t=i/35;
        return <path key={i} opacity={.67+t*.26}
          d={`M 4 ${58-1*t} C ${50-9*t} ${69+41*t} ${64+16*t} ${-45+106*t} ${118+30*t} ${45+26*t} S ${210-16*t} ${-9-72*t} 280 ${58+1*t}`}/>;
      })}
    </g>
  </svg>
}
