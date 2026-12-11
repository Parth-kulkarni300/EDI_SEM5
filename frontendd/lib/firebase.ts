import { getApps, initializeApp, type FirebaseApp } from 'firebase/app'
import { getAuth, GoogleAuthProvider, type Auth, type User } from 'firebase/auth'
import { doc, getFirestore, serverTimestamp, setDoc, type Firestore } from 'firebase/firestore'

const firebaseConfig = {
  apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY,
  authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
  projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
  storageBucket: process.env.NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET,
  messagingSenderId: process.env.NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
  appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID,
  measurementId: process.env.NEXT_PUBLIC_FIREBASE_MEASUREMENT_ID,
}

export function isFirebaseConfigured(): boolean {
  return Boolean(
    firebaseConfig.apiKey &&
      firebaseConfig.authDomain &&
      firebaseConfig.projectId &&
      firebaseConfig.appId,
  )
}

function getOrInitApp(): FirebaseApp | null {
  if (!isFirebaseConfigured()) return null
  return getApps().length > 0 ? getApps()[0] : initializeApp(firebaseConfig)
}

export function getFirebaseAuth(): Auth | null {
  const app = getOrInitApp()
  return app ? getAuth(app) : null
}

export function getFirebaseDb(): Firestore | null {
  const app = getOrInitApp()
  return app ? getFirestore(app) : null
}

export async function saveUserProfile(
  user: User,
  extra?: { name?: string; age?: string; isNewUser?: boolean },
): Promise<void> {
  const db = getFirebaseDb()
  if (!db) return

  const email = (user.email || '').trim().toLowerCase()
  if (!email) return

  const payload: Record<string, unknown> = {
    uid: user.uid,
    email,
    name: extra?.name || user.displayName || email.split('@')[0],
    lastLoginAt: serverTimestamp(),
  }
  if (extra?.age) payload.age = extra.age
  if (extra?.isNewUser) payload.createdAt = serverTimestamp()

  try {
    await Promise.race([
      setDoc(doc(db, 'users', email), payload, { merge: true }),
      new Promise((_, reject) => setTimeout(() => reject(new Error('Firestore timeout')), 4000)),
    ])
  } catch {
    // Non-blocking: Firebase Auth already stores the user account by email
  }
}

export const googleProvider = new GoogleAuthProvider()
