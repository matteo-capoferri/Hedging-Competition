"""Vega derivatives on the archived reference pricer, separate from marking."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import make_collar_pricer_mm, select_vols
from .coordinates import black_vega_delta, quote_jacobian, smile_weights, vanilla_iv

BUMP = 1e-5


def calibration(market, date):
    q = market.cal_days.get(date,market.calibration.iloc[:0])
    q = q.loc[q.actual_underlying_ticker.isin(market.contracts)].copy()
    f,k,t,p,call = arrays(q)
    q["iv"] = vanilla_iv(f,k,t,p,call)
    q["vega"],q["delta"] = black_vega_delta(f,k,t,q.iv.to_numpy(),call)
    q["node_count"] = q.groupby(["actual_underlying_ticker","strike"]).strike.transform("size")
    return q


def arrays(rows):
    return (rows.underlying_settlement.to_numpy(),rows.strike.to_numpy(),
            rows.time_to_expiry_days.to_numpy()/365,rows.settlement_price.to_numpy(),
            rows.option_type.eq("Call").to_numpy())


@dataclass
class Risk:
    state: object
    quotes: pd.DataFrame
    contracts: tuple

    def price(self, curves=None, forwards=None, days=0, settings=None):
        s=self.state
        if not len(s.mask):
            return s.value(np.zeros(2))
        market=s.curves if curves is None else curves
        f=s.forwards if forwards is None else forwards
        time=((s.fixing_dates-s.today).days.to_numpy()+days)/365
        pricing=s.settings if settings is None else settings
        return s.barrels*make_collar_pricer_mm(s.observed,s.mask,np.diff(time,prepend=0.),
                                              *market,pricing)(*f)

    def exposures(self):
        s=self.state
        node=[{k:0. for k in c["K"]} for _,c in s.curves]
        relevant=[]
        diagnostics=[]
        n=len(s.mask)
        if not n:
            return node,relevant,diagnostics
        average=np.where(s.mask,*s.forwards).mean()
        total=n+len(s.observed)
        for key,sign in (("Kp",-1.),("Kc",1.)): # short calls; long put via parity
            equivalent=(total*s.settings[key]-s.observed.sum())/n
            if equivalent<=0:
                continue
            vols=np.asarray(select_vols(equivalent,s.curves[0][0],s.curves[1][0],average,
                                        s.curves[0][1],s.curves[1][1]))
            def price(vol):
                flat=[(ref,{"K":[ref],"IV":[sigma]}) for (ref,_),sigma in zip(s.curves,vol)]
                return self.price(flat,settings=dict(s.settings,Kc=s.settings[key],Kp=0.))
            for c,((ref,curve),active) in enumerate(zip(s.curves,(s.mask.any(),(~s.mask).any()))):
                if not active:
                    continue
                strike=ref*equivalent/average
                shocks=np.eye(2)[c]*BUMP
                vega=sign*(price(vols+shocks)-price(vols-shocks))/(2*BUMP)
                weights=smile_weights(curve["K"],curve["IV"],strike)
                for k,v,w in zip(curve["K"],weights*vega,weights):
                    node[c][k]+=v
                    if abs(w)>1e-7:
                        relevant.append(dict(leg=key,contract=self.contracts[c],strike=k,
                                             equivalent=strike,weight=w,vega=v,
                                             extrapolated=strike<min(curve["K"]) or strike>max(curve["K"])))
            diagnostics.append((key,vols))
        return node,relevant,diagnostics

    def tilt(self, levels, skews, days=0, moves=None):
        shifted=[]
        for (ref,c),a,b in zip(self.state.curves,levels,skews):
            k=np.asarray(c["K"])
            iv=np.maximum(.005,np.asarray(c["IV"])+a+b*np.log(k/ref))
            shifted.append((ref,{"K":k,"IV":iv}))
        forwards=None if moves is None else self.state.forwards+moves
        return self.price(shifted,forwards,days)

    def audit(self,node):
        parallel=[]
        bucket_error=[]
        skew_error=[]
        for j,c in enumerate(node):
            up=np.eye(2)[j]*BUMP
            level=(self.tilt(up,np.zeros(2))-self.tilt(-up,np.zeros(2)))/(2*BUMP)
            shape=(self.tilt(np.zeros(2),up)-self.tilt(np.zeros(2),-up))/(2*BUMP)
            ref=self.state.curves[j][0]
            bucket_error.append(sum(c.values())-level)
            skew_error.append(sum(v*np.log(k/ref) for k,v in c.items())-shape)
            parallel.append(level)
        np.testing.assert_allclose(bucket_error,0.,atol=2.,rtol=0.)
        np.testing.assert_allclose(skew_error,0.,atol=10.,rtol=0.)
        return parallel,max(abs(np.asarray(bucket_error))),max(abs(np.asarray(skew_error)))

    def row_risk(self,node):
        q=self.quotes.copy()
        q["bucket"]=np.array([node[self.contracts.index(c)].get(k,0.)
                              for c,k in zip(q.actual_underlying_ticker,q.strike)])
        q["vega_allocated"]=q.bucket/q.node_count
        q["quote_sensitivity"]=quote_jacobian(q.bucket.to_numpy(),q.node_count.to_numpy(),q.vega.to_numpy())
        return q

    def verify_quote(self,row):
        j=self.contracts.index(row.actual_underlying_ticker)
        f,k,t,p,call=arrays(pd.DataFrame([row]))
        room=min(float(p[0]-max(0.,f[0]-k[0] if call[0] else k[0]-f[0])),
                 float((f[0] if call[0] else k[0])-p[0]))
        bump=min(1e-5,row.vega*row.node_count*1e-6,room/4)
        if bump<1e-8:
            return np.nan
        iv_up=vanilla_iv(f,k,t,p+bump,call)[0]
        iv_down=vanilla_iv(f,k,t,p-bump,call)[0]
        def revalue(iv):
            curves=list(self.state.curves)
            ref,smile=curves[j]
            levels=np.asarray(smile["IV"]).copy()
            index=list(smile["K"]).index(row.strike)
            levels[index]+=(iv-row.iv)/row.node_count
            curves[j]=(ref,dict(smile,IV=levels))
            return self.price(curves)
        return (revalue(iv_up)-revalue(iv_down))/(2*bump)-row.quote_sensitivity

    def coordinate_delta(self,empty):
        """Fixed-strike surfaces, with and without re-inverting prices after a futures move."""
        if not len(self.state.mask):
            return np.zeros(2),np.zeros(2)
        s=self.state
        fixed=[]
        quote=[]
        for j,amount in enumerate(s.forwards*1e-5):
            def value(shift,invert):
                f=s.forwards.copy()
                f[j]+=shift
                curves=[(f[c],curve) for c,(_,curve) in enumerate(s.curves)]
                if invert and not empty[j]:
                    ref,curve=curves[j]
                    rows=self.quotes.loc[self.quotes.actual_underlying_ticker.eq(self.contracts[j])]
                    f0,k,t,p,call=arrays(rows)
                    iv=vanilla_iv(f0+shift,k,t,p,call)
                    new=rows.assign(change=iv-rows.iv.to_numpy()).groupby("strike").change.mean()
                    curves[j]=(ref,dict(curve,IV=np.asarray(curve["IV"])+new.reindex(curve["K"],fill_value=0.).to_numpy()))
                return self.price(curves,f)
            fixed.append((value(amount,False)-value(-amount,False))/(2*amount))
            try:
                quote.append((value(amount,True)-value(-amount,True))/(2*amount) if not empty[j] else np.nan)
            except ValueError:
                quote.append(np.nan)
        return np.asarray(fixed),np.asarray(quote)


