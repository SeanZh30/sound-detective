import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import HW4 from './HW4.jsx';
const sample={filename:'test.wav',label:'Dog bark',actual:3,case:'success',available:true,source_id:'42'};
function setup(predict){
  vi.stubGlobal('fetch',vi.fn(async (url)=>({ok:true,json:async()=>url.endsWith('/samples')?[sample]:url.endsWith('/metrics')?{}:await predict()})));
  return render(<HW4/>);
}
describe('HW4 studio',()=>{
  it('requires audio and shows actionable API errors',async()=>{
    setup(()=>{throw new Error('Choose a valid WAV file.');});
    expect(screen.getByRole('button',{name:'Compare models →'})).toBeDisabled();
    await screen.findByRole('option',{name:/Dog bark/});
    fireEvent.change(screen.getByLabelText('Or explore a test recording'),{target:{value:'test.wav'}});
    fireEvent.click(screen.getByRole('button',{name:'Compare models →'}));
    expect(await screen.findByRole('alert')).toHaveTextContent('Choose a valid WAV file.');
  });
  it('discards a stale prediction after input changes',async()=>{
    let resolve;
    setup(()=>new Promise(r=>{resolve=r;}));
    await screen.findByRole('option',{name:/Dog bark/});
    fireEvent.change(screen.getByLabelText('Or explore a test recording'),{target:{value:'test.wav'}});
    fireEvent.click(screen.getByRole('button',{name:'Compare models →'}));
    await waitFor(()=>expect(resolve).toBeTypeOf('function'));
    fireEvent.change(screen.getByLabelText('Or explore a test recording'),{target:{value:''}});
    resolve({predictions:[],waveform:[],duration:1,feature_ms:1,labels:[]});
    await waitFor(()=>expect(screen.queryByText('One recording. Three perspectives.')).not.toBeInTheDocument());
    expect(screen.getByRole('button',{name:'Compare models →'})).toBeDisabled();
  });
});
