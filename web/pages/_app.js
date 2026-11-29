import 'antd/dist/reset.css';
import '../styles/globals.css';
import { useMemo } from 'react'; 
import { useRouter } from 'next/router';
import Head from 'next/head';
import { GoogleAnalytics } from '@next/third-parties/google'

function MyApp({ Component, pageProps }) {
  const router = useRouter(); // Use useRouter from next/router
  const basePath = useMemo(() => router.basePath, [router])

  return (<>
    <Head>
      <title>Latent Taxonomy — Sparse Autoencoder Feature Explorer</title>
      <link rel="icon" href={`${basePath}/favicon.ico`} />
    </Head>
    <Component {...pageProps} />
    {process.env.NODE_ENV === 'production' && (
      <GoogleAnalytics gaId="G-W8EM95KSJZ" />
    )}
  </>)
}

export default MyApp;