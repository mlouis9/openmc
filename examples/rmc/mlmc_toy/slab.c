/* Energy-exact, space-approximate coupling in a periodic 1D fuel/moderator slab cell.
   Fuel |x| < t/2: U-238 (7 Breit-Wigner capture resonances + 9 b potential) and O (2 x 3.8 b) per U atom,
   number density n_U; moderator: carbon. Source 1 keV, isotropic, uniform in the fuel; capture before 1 eV.
   High fidelity: CE slab transport (flights through the periodic cell). Low fidelity: two-region collision
   probabilities with the rational (Wigner) escape approximation, the same CE cross sections, and the same
   random numbers (region decision from the flight uniform, nuclide and energy uniforms shared).
   Implicit capture in both. Reports Var/hist of hi, lo and the coupled difference. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2];
static inline uint64_t nx(void){uint64_t s0=s[0],s1=s[1],r=s0+s1;s1^=s0;s[0]=((s0<<55)|(s0>>9))^s1^(s1<<14);s[1]=(s1<<36)|(s1>>28);return r;}
static inline double U(void){double u;do u=(nx()>>11)*0x1.0p-53;while(u==0);return u;}
#define NR 7
static const double E0[NR]={6.674,20.87,36.68,66.03,80.75,102.56,116.9};
static const double Gn[NR]={1.52e-3,10.26e-3,34.13e-3,24.6e-3,1.865e-3,70.9e-3,25.5e-3};
static const double Gg[NR]={23e-3,22.9e-3,22.9e-3,23.3e-3,23e-3,25e-3,23e-3};
static double sigc_U(double E){double t=0;for(int i=0;i<NR;i++){double G=Gn[i]+Gg[i];double s0=2.608e6*(239.0*239.0)/(238.0*238.0)*Gn[i]/(E0[i]*G);double x=2*(E-E0[i])/G;t+=s0*(Gg[i]/G)*sqrt(E0[i]/E)/(1+x*x);}return t;}
#define Emin 1.0
#define Esrc 1000.0
static const double aC=0.716,aU=0.98328,aO=0.7785;
static double nU,nC,t,p;   /* 1/(b cm) densities, fuel thickness, pitch (cm) */
/* macroscopic, per cm */
static inline void xs(int r,double E,double*sc,double*st){if(r==0){double c=sigc_U(E);*sc=nU*c;*st=nU*(c+9.0+7.6);}else{*sc=0;*st=nC*4.7;}}
static inline double alpha(int r,double u){if(r==1)return aC; return u<9.0/16.6?aU:aO;}
int main(int argc,char**argv){
  long N=atol(argv[1]); t=atof(argv[2]); p=atof(argv[3]); nU=atof(argv[4]); nC=atof(argv[5]);
  s[0]=99;s[1]=1234567;
  double VF=t, VM=p-t;
  double Sh=0,Sh2=0,Sl=0,Sl2=0,D=0,D2=0; long disc=0,steps=0;
  for(long h=0;h<N;h++){
    double x=(U()-0.5)*t, mu=2*U()-1; double Eh=Esrc,El=Esrc,wh=1,wl=1,yh=0,yl=0; int rh=0,rl=0, ah=1,al=1;
    while(ah||al){double ud=U(),un=U(),ue=U(),um=U();
      if(ah){ /* flight from x in direction mu through the periodic cell */
        double sc,st; double tau=-log(ud); int r=rh;
        for(;;){ xs(r,Eh,&sc,&st);
          double xr=fmod(x+p/2+10*p,p)-p/2; /* position in cell */
          double db; if(fabs(mu)<1e-12)db=1e30; else if(r==0) db=(mu>0?(t/2-xr):(xr+t/2))/fabs(mu);
          else { if(mu>0) db=(xr>=t/2? (p-t/2-xr)+0: (-t/2-xr))/mu; else db=(xr<=-t/2? (xr-(-p+t/2)) : (xr-t/2))/(-mu);
                 if(db<0) db=0; }
          if(tau<st*db){x=xr+mu*tau/st;break;} tau-=st*db; x=xr+mu*db; x+= (mu>0?1e-12:-1e-12); r=1-r; }
        rh=r; xs(rh,Eh,&sc,&st); yh+=wh*sc/st; wh*=(st-sc)/st; double a=alpha(rh,un); Eh*=a+(1-a)*ue; mu=2*um-1;
        if(Eh<Emin||wh<1e-10)ah=0; }
      if(al){ double scF,stF,scM,stM; xs(0,El,&scF,&stF); xs(1,El,&scM,&stM);
        double Pesc=1/(1+stF*2*t); double PFF=1-Pesc; double PMF=stF*VF*Pesc/(stM*VM); if(PMF>1)PMF=1;
        double Pstay = rl==0?PFF:1-PMF;
        /* hi stays in its region for large ud (short flights): stay iff ud > 1 - Pstay */
        int r = (ud>1-Pstay)? rl : 1-rl; if(r!=rh && ah) disc++; steps++;
        rl=r; double sc=r==0?scF:scM, st=r==0?stF:stM; yl+=wl*sc/st; wl*=(st-sc)/st; double a=alpha(rl,un); El*=a+(1-a)*ue;
        if(El<Emin||wl<1e-10)al=0; }
    }
    Sh+=yh;Sh2+=yh*yh;Sl+=yl;Sl2+=yl*yl;double d=yh-yl;D+=d;D2+=d*d;}
  double vh=Sh2/N-(Sh/N)*(Sh/N),vl=Sl2/N-(Sl/N)*(Sl/N),vd=D2/N-(D/N)*(D/N);
  printf("t %.2f p %.2f: p_hi %.5f p_lo %.5f | var/hist hi %.4f lo %.4f diff %.4f (ratio %.3f) | region discordance per step %.3f\n",t,p,Sh/N,Sl/N,vh,vl,vd,vd/vh,(double)disc/steps);
  return 0;}
